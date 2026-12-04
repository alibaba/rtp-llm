#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/prefill_progress/PrefillProgress.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/TreeLogitsProcessor.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <c10/core/InferenceMode.h>
#include <sstream>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_token_gather.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_prepare.h"
#endif
#include "autil/TimeUtility.h"
#include "rtp_llm/cpp/utils/MtpFusion.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <limits>
#include <cstdlib>
#include <memory>
#include <initializer_list>
#include <utility>
#include <thread>
#include <random>
#include <string>
#include <vector>
// REBASE CONFLICT CONTEXT(b08feda05): source branch added atomic log budget for
// MTP graft prefill cudagraph diagnostics. Keep `<atomic>`; ATen CUDA is
// already included inside the CUDA guard above in the new base.
#include <atomic>

namespace rtp_llm {

namespace {

class ProfileStepGuard {
public:
    ProfileStepGuard(const std::function<void()>& start, const std::function<void()>& finish): finish_(finish) {
        if (start) {
            start();
        }
    }

    ~ProfileStepGuard() {
        if (finish_) {
            finish_();
        }
    }

private:
    const std::function<void()>& finish_;
};

struct CachedEnvFlag {
    const char* env_name;
    const char* log_tag;
    const char* label;
    bool        on;
    std::string value;
};

CachedEnvFlag cacheEnvFlag(const char* env_name, const char* log_tag, const char* label, bool default_on = false) {
    const char* env = std::getenv(env_name);
    return CachedEnvFlag{env_name,
                         log_tag,
                         label,
                         env ? std::string(env) == "1" : default_on,
                         env ? env : (default_on ? "1 (default)" : "(unset)")};
}

void logCachedEnvFlag(const CachedEnvFlag& flag) {
    RTP_LLM_LOG_INFO(
        "[%s] %s=%s -> %s=%d", flag.log_tag, flag.env_name, flag.value.c_str(), flag.label, static_cast<int>(flag.on));
}

bool cacheDebugFlag(const char* env_name) {
    const char* env = std::getenv(env_name);
    return env != nullptr && std::string(env) != "0";
}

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

const CachedEnvFlag kMtpDeviceInputFlag = cacheEnvFlag("RTP_LLM_DEVICE_INPUT", "mtp-device-input", "enabled");
const CachedEnvFlag kMtpDeviceInputCheckFlag =
    cacheEnvFlag("RTP_LLM_DEVICE_INPUT_CHECK", "mtp-device-input", "enabled");
const CachedEnvFlag kStreamAsyncFlag = cacheEnvFlag("RTP_LLM_STREAM_ASYNC", "stream-async", "useStreamAsync");
const CachedEnvFlag kAsyncDeviceStateFlag =
    cacheEnvFlag("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "async-device-state", "enabled");
const CachedEnvFlag kDropBroadSyncFlag = cacheEnvFlag("RTP_LLM_DROP_BROAD_SYNC", "drop-broad-sync", "enabled");
const CachedEnvFlag kForwardOverlapFlag =
    cacheEnvFlag("RTP_LLM_MTP_FORWARD_OVERLAP", "mtp-forward-overlap", "enabled", /*default_on=*/true);
const CachedEnvFlag kAsyncPrepareFlag = cacheEnvFlag("RTP_LLM_MTP_ASYNC_PREPARE", "async-prepare", "enabled");
const CachedEnvFlag kMtpIndexerShareFlag =
    cacheEnvFlag("RTP_LLM_ENABLE_MTP_INDEXER_SHARE", "mtp-indexer-share", "enabled");
const bool kDebugTargetVerifyInputEnabled  = cacheDebugFlag("RTP_LLM_DEBUG_TARGET_VERIFY_INPUT");
const bool kDebugCompareSpPrefillEnabled   = cacheDebugFlag("RTP_LLM_COMPARE_SP_PREFILL");
const bool kDebugMtpPrefillDataEnabled     = cacheDebugFlag("RTP_LLM_DEBUG_MTP_PREFILL_DATA");
const bool kDebugMtpDecodeDataEnabled      = cacheDebugFlag("RTP_LLM_DEBUG_MTP_DECODE_DATA");
const bool kDisableSpPrefillCudaGraphByEnv = []() {
    const char* env = std::getenv("DISABLE_SP_PREFILL_CUDA_GRAPH");
    return env != nullptr && std::string(env) == "1";
}();
const bool kForceSpPrefillCudaGraphByEnv = []() {
    const char* env = std::getenv("RTP_LLM_FORCE_SP_PREFILL_CUDA_GRAPH");
    return env != nullptr && std::string(env) == "1";
}();

bool debugTargetVerifyInputEnabled() {
    static const bool logged = []() {
        if (kDebugTargetVerifyInputEnabled) {
            RTP_LLM_LOG_WARNING("[debug-target-verify] enabled; this performs D2H copies and serializes the hot path");
        }
        return true;
    }();
    (void)logged;
    return kDebugTargetVerifyInputEnabled;
}

bool debugCompareSpPrefillEnabled() {
    static const bool logged = []() {
        if (kDebugCompareSpPrefillEnabled) {
            RTP_LLM_LOG_WARNING("[debug-sp-prefill] enabled; this runs an extra eager draft-prefill forward");
        }
        return true;
    }();
    (void)logged;
    return kDebugCompareSpPrefillEnabled;
}

bool debugMtpPrefillDataEnabled() {
    static const bool logged = []() {
        if (kDebugMtpPrefillDataEnabled) {
            RTP_LLM_LOG_WARNING("[debug-mtp-prefill-data] enabled; this records stage tensors for graph/eager diff");
        }
        return true;
    }();
    (void)logged;
    return kDebugMtpPrefillDataEnabled;
}

bool debugMtpDecodeDataEnabled() {
    static const bool logged = []() {
        if (kDebugMtpDecodeDataEnabled) {
            RTP_LLM_LOG_WARNING(
                "[debug-mtp-decode-data] enabled; tensor summaries may perform D2H copies and serialize debugging runs");
        }
        return true;
    }();
    (void)logged;
    return kDebugMtpDecodeDataEnabled;
}

std::string debugTensorSummary(const torch::Tensor& tensor, int64_t limit = 8) {
    if (!tensor.defined()) {
        return "None";
    }
    std::ostringstream oss;
    oss << "shape=[";
    for (int64_t i = 0; i < tensor.dim(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << tensor.size(i);
    }
    oss << "] device=" << tensor.device() << " dtype=" << tensor.dtype() << " numel=" << tensor.numel();
    if (tensor.numel() == 0) {
        return oss.str();
    }
    try {
        auto flat  = tensor.reshape({-1});
        auto count = std::min<int64_t>(limit, flat.numel());
        auto head  = flat.slice(0, 0, count);
        if (head.device().is_cuda()) {
            head = head.cpu();
        }
        oss << " head=" << head;
    } catch (const std::exception& e) {
        oss << " summary_error=" << e.what();
    }
    return oss.str();
}

void logMtpDecodeModelInput(const char* tag, const GptModelInputs& input) {
    if (!debugMtpDecodeDataEnabled()) {
        return;
    }
    if (input.is_fake_stream) {
        static std::atomic<int> fake_log_budget{16};
        if (fake_log_budget.fetch_sub(1, std::memory_order_relaxed) <= 0) {
            return;
        }
    }
    static std::atomic<int> debug_log_budget{512};
    if (debug_log_budget.fetch_sub(1, std::memory_order_relaxed) <= 0) {
        return;
    }
    RTP_LLM_LOG_INFO("[debug-mtp-decode-data][%s] combo=%s input_lengths=%s sequence_lengths=%s "
                     "prefix_lengths=%s sequence_lengths_plus_1=%s lm_output_indexes=%s "
                     "last_hidden=%s kv_kernel=%s kv_block=%s is_target_verify=%d is_fake_stream=%d",
                     tag,
                     debugTensorSummary(input.combo_tokens).c_str(),
                     debugTensorSummary(input.input_lengths).c_str(),
                     debugTensorSummary(input.sequence_lengths).c_str(),
                     debugTensorSummary(input.prefix_lengths).c_str(),
                     debugTensorSummary(input.sequence_lengths_plus_1).c_str(),
                     debugTensorSummary(input.lm_output_indexes).c_str(),
                     debugTensorSummary(input.last_hidden_states, 0).c_str(),
                     debugTensorSummary(input.kv_cache_kernel_block_id, 0).c_str(),
                     debugTensorSummary(input.kv_cache_block_id, 0).c_str(),
                     static_cast<int>(input.is_target_verify),
                     static_cast<int>(input.is_fake_stream));
}

void logMtpDecodeModelOutput(const char* tag, const GptModelOutputs& output, bool is_fake_stream = false) {
    if (!debugMtpDecodeDataEnabled()) {
        return;
    }
    if (is_fake_stream) {
        static std::atomic<int> fake_log_budget{16};
        if (fake_log_budget.fetch_sub(1, std::memory_order_relaxed) <= 0) {
            return;
        }
    }
    static std::atomic<int> debug_log_budget{512};
    if (debug_log_budget.fetch_sub(1, std::memory_order_relaxed) <= 0) {
        return;
    }
    RTP_LLM_LOG_INFO("[debug-mtp-decode-data][%s] logits=%s hidden=%s all_hidden=%s is_fake_stream=%d",
                     tag,
                     debugTensorSummary(output.logits, 0).c_str(),
                     debugTensorSummary(output.hidden_states, 0).c_str(),
                     debugTensorSummary(output.all_hidden_states, 0).c_str(),
                     static_cast<int>(is_fake_stream));
}

std::string debugTensorDiffSummary(const torch::Tensor& lhs, const torch::Tensor& rhs) {
    if (!lhs.defined() || !rhs.defined()) {
        return std::string("lhs=") + (lhs.defined() ? "defined" : "None")
               + " rhs=" + (rhs.defined() ? "defined" : "None");
    }
    if (lhs.sizes() != rhs.sizes()) {
        std::ostringstream oss;
        oss << "shape_mismatch lhs=" << debugTensorSummary(lhs, 0) << " rhs=" << debugTensorSummary(rhs, 0);
        return oss.str();
    }
    if (lhs.numel() == 0) {
        return "empty";
    }
    try {
        auto  lhs_f          = lhs.to(torch::kFloat32);
        auto  rhs_f          = rhs.to(torch::kFloat32);
        auto  lhs_nan        = torch::isnan(lhs_f);
        auto  rhs_nan        = torch::isnan(rhs_f);
        auto  both_nan       = torch::logical_and(lhs_nan, rhs_nan);
        auto  mismatch       = torch::logical_and(torch::ne(lhs_f, rhs_f), torch::logical_not(both_nan));
        auto  finite         = torch::logical_and(torch::isfinite(lhs_f), torch::isfinite(rhs_f));
        auto  finite_count   = finite.to(torch::kInt64).sum().item<int64_t>();
        auto  mismatch_count = mismatch.to(torch::kInt64).sum().item<int64_t>();
        auto  lhs_nan_count  = lhs_nan.to(torch::kInt64).sum().item<int64_t>();
        auto  rhs_nan_count  = rhs_nan.to(torch::kInt64).sum().item<int64_t>();
        float max_diff       = 0.0f;
        float mean           = 0.0f;
        if (finite_count > 0) {
            auto diff = (lhs_f - rhs_f).abs().masked_select(finite);
            max_diff  = diff.max().item<float>();
            mean      = diff.mean().item<float>();
        }
        std::ostringstream oss;
        oss << "max_abs=" << max_diff << " mean_abs=" << mean << " finite_count=" << finite_count
            << " mismatch_count=" << mismatch_count << " lhs_nan=" << lhs_nan_count << " rhs_nan=" << rhs_nan_count;
        return oss.str();
    } catch (const std::exception& e) {
        return std::string("diff_error=") + e.what();
    }
}

torch::Tensor tryGetMtpDebugTensor(ModelBase* model, const std::string& name, int64_t num_rows) {
    auto* py_model = dynamic_cast<PyWrappedModel*>(model);
    if (py_model == nullptr) {
        return torch::Tensor();
    }
    try {
        return py_model->getPythonDebugTensor(name, num_rows);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("[debug-mtp-prefill-data] get %s failed: %s", name.c_str(), e.what());
        return torch::Tensor();
    }
}

torch::Tensor tryGetMtpDebugKvCache(ModelBase* model, int64_t layer_idx, int64_t max_blocks) {
    auto* py_model = dynamic_cast<PyWrappedModel*>(model);
    if (py_model == nullptr) {
        return torch::Tensor();
    }
    try {
        return py_model->getPythonDebugKvCache(layer_idx, max_blocks);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("[debug-mtp-prefill-data] get kv cache failed: %s", e.what());
        return torch::Tensor();
    }
}

void logMtpPrefillStageDiffs(ModelBase* graph_model, ModelBase* eager_model, int64_t num_rows) {
    if (!debugMtpPrefillDataEnabled()) {
        return;
    }
    static std::atomic<int> log_budget{8};
    if (log_budget.fetch_sub(1, std::memory_order_relaxed) <= 0) {
        return;
    }
    const char* names[] = {"input_ids",
                           "input_hiddens",
                           "input_lengths",
                           "prefix_lengths",
                           "cu_seqlens",
                           "cu_kv_seqlens",
                           "kv_cache_kernel_block_id_device",
                           "kv_cache_kernel_block_id_group0",
                           "kv_cache_block_id_device",
                           "fc_hidden",
                           "layer0_hidden",
                           "layer0_residual",
                           "pre_norm_hidden"};
    for (const char* name : names) {
        auto graph_tensor = tryGetMtpDebugTensor(graph_model, name, num_rows);
        auto eager_tensor = tryGetMtpDebugTensor(eager_model, name, num_rows);
        RTP_LLM_LOG_INFO("[debug-mtp-prefill-data] %s graph=%s eager=%s diff=%s",
                         name,
                         debugTensorSummary(graph_tensor, 4).c_str(),
                         debugTensorSummary(eager_tensor, 4).c_str(),
                         debugTensorDiffSummary(graph_tensor, eager_tensor).c_str());
    }
}

std::string debugLogitsTopKSummary(const torch::Tensor& logits, int64_t k = 8) {
    if (!logits.defined() || logits.numel() == 0 || logits.dim() != 2 || logits.size(0) == 0) {
        return "None";
    }
    try {
        auto row     = logits[0].to(torch::kFloat32);
        auto topk    = row.topk(std::min<int64_t>(k, row.size(0)));
        auto values  = std::get<0>(topk);
        auto indices = std::get<1>(topk);
        if (values.device().is_cuda()) {
            values = values.cpu();
        }
        if (indices.device().is_cuda()) {
            indices = indices.cpu();
        }
        std::ostringstream oss;
        oss << "ids=" << indices << " values=" << values;
        return oss.str();
    } catch (const std::exception& e) {
        return std::string("topk_error=") + e.what();
    }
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

bool isMtpRowDone(const GenerateStreamPtr& stream) {
    return stream->hasError() || stream->isSubGenerateDoneWithoutLock(0);
}

bool hasSpecLogitsProcessor(const std::list<GenerateStreamPtr>& streams, bool skip_finished = false) {
    for (const auto& stream : streams) {
        if (skip_finished && isMtpRowDone(stream)) {
            continue;
        }
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (std::dynamic_pointer_cast<SpecLogitsProcessor>(processor) != nullptr) {
                return true;
            }
        }
    }
    return false;
}

bool hasUnsupportedMtpStatefulLogitsProcessor(const std::list<GenerateStreamPtr>& streams) {
    for (const auto& stream : streams) {
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor == nullptr || std::dynamic_pointer_cast<SpecLogitsProcessor>(processor) != nullptr) {
                continue;
            }
            if (processor->isStateful() || std::dynamic_pointer_cast<TreeLogitsProcessor>(processor) != nullptr) {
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

void applySpecLogitsAcceptLenCap(const SamplerInputs&                   sampler_input,
                                 const SamplerOutput&                   target_sampler_output,
                                 speculative::SpeculativeSamplerOutput& output,
                                 int64_t                                batch_size,
                                 int64_t                                propose_step) {
    if (!sampler_input.spec_cap_gpu.defined()) {
        return;
    }
    if (target_sampler_output.deferred_token_sampling) {
        if (sampler_input.spec_mask_consumed_event) {
            sampler_input.spec_mask_consumed_event->record(cuda_graph::graphGetCurrentStream());
        }
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(output.accept_len.defined() && output.accept_len.is_cuda(),
                            "spec logits cap requires CUDA accept_len");

    if (sampler_input.spec_mask_ready_event) {
        sampler_input.spec_mask_ready_event->block(cuda_graph::graphGetCurrentStream());
    }
    recordSpecTensorUseOnCurrentStream(sampler_input.spec_cap_gpu);
    auto cap_gpu      = sampler_input.spec_cap_gpu.to(output.accept_len.options());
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
    auto cap_index =
        sampler_input.spec_cap_gpu.to(torch::TensorOptions().device(output.accept_tokens.device()).dtype(torch::kLong));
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
    output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    // The spec artifact is read by logits masking before sampling and by cap
    // application here. Recording after cap keeps future artifact pools from
    // reusing mask/cap storage before the sampler stream has consumed both.
    if (sampler_input.spec_mask_consumed_event) {
        sampler_input.spec_mask_consumed_event->record(cuda_graph::graphGetCurrentStream());
    }
}

// REBASE CONFLICT CONTEXT(3a29591e6): source branch added this CP-context
// helper; new base already has spec-logits accept-len cap helper above. Keep
// both helpers in the anonymous namespace.
bool isCpContextRequest(const ParallelismConfig& parallelism_config, const GptModelInputs& input) {
    return parallelism_config.prefill_cp_config.is_enabled() && input.input_lengths.defined()
           && input.sequence_lengths.defined() && input.input_lengths.size(0) != input.sequence_lengths.size(0);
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

void validateMtpTargetLogprobRows(const MtpTargetLogprobs&    target_logprobs,
                                  const std::vector<int64_t>& source_row_indices) {
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    const int64_t requested_row_count = static_cast<int64_t>(source_row_indices.size());
    RTP_LLM_CHECK_WITH_INFO(requested_row_count <= target_logprobs.raw_logits.size(0),
                            "requested MTP logprob rows %ld exceed captured logits rows %ld",
                            requested_row_count,
                            target_logprobs.raw_logits.size(0));
    for (const int64_t row : source_row_indices) {
        RTP_LLM_CHECK_WITH_INFO(row >= 0 && row < target_logprobs.raw_logits.size(0),
                                "requested MTP logprob row %ld is outside [0, %ld)",
                                row,
                                target_logprobs.raw_logits.size(0));
    }
}

bool isIdentityMtpTargetLogprobRows(const std::vector<int64_t>& source_row_indices, int64_t row_count) {
    if (static_cast<int64_t>(source_row_indices.size()) != row_count) {
        return false;
    }
    for (int64_t row = 0; row < row_count; ++row) {
        if (source_row_indices[row] != row) {
            return false;
        }
    }
    return true;
}

torch::Tensor materializeMtpTargetLogprobRowIndices(MtpTargetLogprobs&          target_logprobs,
                                                    const std::vector<int64_t>& source_row_indices) {
    validateMtpTargetLogprobRows(target_logprobs, source_row_indices);
    const int64_t requested_row_count = static_cast<int64_t>(source_row_indices.size());
    if (target_logprobs.raw_logits.is_cuda()) {
        target_logprobs.source_row_indices_cpu_owner = torch::empty(
            {requested_row_count}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
        std::copy(source_row_indices.begin(),
                  source_row_indices.end(),
                  target_logprobs.source_row_indices_cpu_owner.data_ptr<int64_t>());
        target_logprobs.source_row_indices = target_logprobs.source_row_indices_cpu_owner.to(
            target_logprobs.raw_logits.device(), torch::kInt64, /*non_blocking=*/true, /*copy=*/true);
    } else {
        target_logprobs.source_row_indices =
            torch::tensor(source_row_indices, torch::TensorOptions().dtype(torch::kInt64));
    }
    return target_logprobs.source_row_indices;
}

void selectMtpTargetLogprobRows(MtpTargetLogprobs& target_logprobs, const std::vector<int64_t>& source_row_indices) {
    if (source_row_indices.empty()) {
        return;
    }
    validateMtpTargetLogprobRows(target_logprobs, source_row_indices);

    if (isIdentityMtpTargetLogprobRows(source_row_indices, target_logprobs.raw_logits.size(0))) {
        return;
    }

    materializeMtpTargetLogprobRowIndices(target_logprobs, source_row_indices);
    target_logprobs.raw_logits =
        target_logprobs.raw_logits.index_select(/*dim=*/0, target_logprobs.source_row_indices).detach();
    target_logprobs.retains_full_lm_head_storage = false;
}

std::vector<int64_t> mapDenseMtpLogprobRowsToCapturedRows(const MtpTargetLogprobs&    target_logprobs,
                                                          const std::vector<int64_t>& selected_dense_row_indices) {
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.dense_row_count > 0, "MTP target logprobs have no dense capture row count");

    if (target_logprobs.captured_dense_row_indices.empty()) {
        std::vector<int64_t> compact_rows;
        compact_rows.reserve(selected_dense_row_indices.size());
        for (const int64_t dense_row : selected_dense_row_indices) {
            RTP_LLM_CHECK_WITH_INFO(dense_row >= 0 && dense_row < target_logprobs.dense_row_count,
                                    "selected dense MTP logprob row %ld is outside [0, %ld)",
                                    dense_row,
                                    target_logprobs.dense_row_count);
            compact_rows.push_back(dense_row);
        }
        return compact_rows;
    }

    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(target_logprobs.captured_dense_row_indices.size())
                                == target_logprobs.raw_logits.size(0),
                            "captured MTP dense-row map has %ld entries for %ld compact logits rows",
                            static_cast<int64_t>(target_logprobs.captured_dense_row_indices.size()),
                            target_logprobs.raw_logits.size(0));
    std::vector<int64_t> dense_to_compact(target_logprobs.dense_row_count, -1);
    for (int64_t compact_row = 0; compact_row < target_logprobs.raw_logits.size(0); ++compact_row) {
        const int64_t dense_row = target_logprobs.captured_dense_row_indices[compact_row];
        RTP_LLM_CHECK_WITH_INFO(dense_row >= 0 && dense_row < target_logprobs.dense_row_count,
                                "captured dense MTP logprob row %ld is outside [0, %ld)",
                                dense_row,
                                target_logprobs.dense_row_count);
        RTP_LLM_CHECK_WITH_INFO(
            dense_to_compact[dense_row] < 0, "captured dense MTP logprob row %ld appears more than once", dense_row);
        dense_to_compact[dense_row] = compact_row;
    }

    std::vector<int64_t> compact_rows;
    compact_rows.reserve(selected_dense_row_indices.size());
    for (const int64_t dense_row : selected_dense_row_indices) {
        RTP_LLM_CHECK_WITH_INFO(dense_row >= 0 && dense_row < target_logprobs.dense_row_count,
                                "selected dense MTP logprob row %ld is outside [0, %ld)",
                                dense_row,
                                target_logprobs.dense_row_count);
        RTP_LLM_CHECK_WITH_INFO(
            dense_to_compact[dense_row] >= 0, "selected dense MTP logprob row %ld was not captured", dense_row);
        compact_rows.push_back(dense_to_compact[dense_row]);
    }
    return compact_rows;
}

torch::Tensor alignMtpEmittedTokenIdsToCapturedRows(MtpTargetLogprobs&   target_logprobs,
                                                    const torch::Tensor& emitted_token_ids) {
    auto flattened_ids = emitted_token_ids.reshape({-1}).contiguous();
    RTP_LLM_CHECK_WITH_INFO(flattened_ids.numel() == target_logprobs.dense_row_count,
                            "MTP emitted token rows %ld do not match dense capture rows %ld",
                            flattened_ids.numel(),
                            target_logprobs.dense_row_count);
    RTP_LLM_CHECK_WITH_INFO(flattened_ids.device() == target_logprobs.raw_logits.device(),
                            "MTP target logits and emitted token IDs must share a device");
    if (target_logprobs.captured_dense_row_indices.empty()) {
        return flattened_ids;
    }

    RTP_LLM_CHECK_WITH_INFO(target_logprobs.source_row_indices.defined(),
                            "compact MTP capture is missing its dense-row index tensor");
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.source_row_indices.numel() == target_logprobs.raw_logits.size(0),
                            "compact MTP capture index count %ld does not match logits rows %ld",
                            target_logprobs.source_row_indices.numel(),
                            target_logprobs.raw_logits.size(0));
    recordSpecTensorUseOnCurrentStream(flattened_ids);
    recordSpecTensorUseOnCurrentStream(target_logprobs.source_row_indices);
    return flattened_ids.index_select(/*dim=*/0, target_logprobs.source_row_indices);
}

void computeMtpTargetLogprobRowStatistics(MtpTargetLogprobs& target_logprobs) {
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    RTP_LLM_CHECK(target_logprobs.raw_logits.dim() == 2);
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.raw_logits.size(0) > 0,
                            "MTP target logprobs require at least one emitted row");
    RTP_LLM_CHECK(!target_logprobs.row_max.defined());
    RTP_LLM_CHECK(!target_logprobs.row_shifted_logsumexp.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logits.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logprob_token_ids.defined());

    target_logprobs.row_max =
        torch::empty({target_logprobs.raw_logits.size(0)},
                     target_logprobs.raw_logits.options().dtype(torch::kFloat32).requires_grad(false));
    target_logprobs.row_shifted_logsumexp = torch::empty_like(target_logprobs.row_max);
#if USING_CUDA
    if (target_logprobs.raw_logits.is_cuda()) {
        invokeMtpRowLogSoftmaxStats(target_logprobs.raw_logits,
                                    target_logprobs.row_max,
                                    target_logprobs.row_shifted_logsumexp,
                                    target_logprobs.raw_logits.size(1),
                                    cuda_graph::graphGetCurrentStream().stream());
    } else
#endif
    {
        auto fp32_logits        = target_logprobs.raw_logits.to(torch::kFloat32);
        target_logprobs.row_max = std::get<0>(fp32_logits.max(/*dim=*/-1));
        target_logprobs.row_shifted_logsumexp =
            torch::logsumexp(fp32_logits - target_logprobs.row_max.unsqueeze(1), /*dim=*/-1);
    }

    const int64_t top_k = std::min<int64_t>(target_logprobs.requested_top_logprobs, target_logprobs.raw_logits.size(1));
    if (top_k > 0) {
        auto topk_result                      = target_logprobs.raw_logits.topk(top_k, -1, true, true);
        target_logprobs.top_logits            = std::get<0>(topk_result);
        target_logprobs.top_logprob_token_ids = std::get<1>(topk_result).to(torch::kInt32);
    } else {
        target_logprobs.top_logits =
            torch::empty({target_logprobs.raw_logits.size(0), 0}, target_logprobs.raw_logits.options());
        target_logprobs.top_logprob_token_ids = torch::empty({target_logprobs.raw_logits.size(0), 0},
                                                             target_logprobs.raw_logits.options().dtype(torch::kInt32));
    }
}

}  // namespace

MtpTargetLogprobs captureMtpTargetLogprobs(const torch::Tensor&        logits,
                                           int64_t                     max_top_logprobs,
                                           int64_t                     real_vocab_size,
                                           const std::vector<int64_t>& captured_dense_row_indices) {
    RTP_LLM_CHECK(logits.defined());
    RTP_LLM_CHECK(logits.dim() == 2);
    RTP_LLM_CHECK_WITH_INFO(real_vocab_size > 0 && real_vocab_size <= logits.size(1),
                            "real vocab size %ld must be in [1, logits width %ld]",
                            real_vocab_size,
                            logits.size(1));

    MtpTargetLogprobs result;
    result.raw_logits                   = logits.narrow(/*dim=*/1, /*start=*/0, real_vocab_size);
    result.dense_row_count              = logits.size(0);
    result.retains_full_lm_head_storage = true;
    result.requested_top_logprobs       = std::min<int64_t>(std::max<int64_t>(max_top_logprobs, 0), real_vocab_size);

    // An explicit full identity has the same zero-copy semantics as the empty
    // sentinel returned when every stream asks for logprobs.
    if (!captured_dense_row_indices.empty()
        && !isIdentityMtpTargetLogprobRows(captured_dense_row_indices, result.dense_row_count)) {
        result.captured_dense_row_indices = captured_dense_row_indices;
        selectMtpTargetLogprobRows(result, captured_dense_row_indices);
    }
    return result;
}

MtpTargetLogprobs
captureMtpDecodeTargetLogprobs(const torch::Tensor& logits, int64_t max_top_logprobs, int64_t real_vocab_size) {
    // Acceptance is the first point where decode knows both which streams
    // requested logprobs and which of their P+1 rows were emitted. Deferring
    // selection avoids a pre-acceptance [R,V] index_select for dense mixed
    // batches while preserving the original LM-head storage as an O(1) view.
    return captureMtpTargetLogprobs(logits, max_top_logprobs, real_vocab_size);
}

MtpTargetLogprobs computeMtpTargetLogprobs(const torch::Tensor&        logits,
                                           int64_t                     max_top_logprobs,
                                           int64_t                     real_vocab_size,
                                           const std::vector<int64_t>& source_row_indices) {
    auto result = captureMtpTargetLogprobs(logits, max_top_logprobs, real_vocab_size, source_row_indices);
    computeMtpTargetLogprobRowStatistics(result);
    return result;
}

void finalizeMtpTargetLogprobs(MtpTargetLogprobs&   target_logprobs,
                               const torch::Tensor& emitted_token_ids,
                               const torch::Tensor& raw_logits_override) {
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.defined(), "cannot finalize undefined MTP target logprobs");
    RTP_LLM_CHECK_WITH_INFO(!target_logprobs.finalized(), "MTP target logprobs were finalized more than once");
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    RTP_LLM_CHECK(target_logprobs.row_max.defined());
    RTP_LLM_CHECK(target_logprobs.row_shifted_logsumexp.defined());
    RTP_LLM_CHECK(target_logprobs.top_logits.defined());
    RTP_LLM_CHECK(target_logprobs.top_logprob_token_ids.defined());
    RTP_LLM_CHECK(emitted_token_ids.defined());

    auto flattened_ids = emitted_token_ids.reshape({-1});
    if (target_logprobs.source_row_indices.defined()) {
        RTP_LLM_CHECK(target_logprobs.source_row_indices.device() == target_logprobs.raw_logits.device());
        flattened_ids = flattened_ids.to(target_logprobs.raw_logits.device(), torch::kLong, false, false)
                            .index_select(/*dim=*/0, target_logprobs.source_row_indices);
    } else {
        RTP_LLM_CHECK_WITH_INFO(flattened_ids.numel() == target_logprobs.raw_logits.size(0),
                                "MTP emitted token rows %ld do not match target rows %ld",
                                flattened_ids.numel(),
                                target_logprobs.raw_logits.size(0));
        flattened_ids = flattened_ids.to(target_logprobs.raw_logits.device(), torch::kLong, false, false);
    }
    RTP_LLM_CHECK(flattened_ids.numel() == target_logprobs.raw_logits.size(0));

    const auto& raw_logits = raw_logits_override.defined() ? raw_logits_override : target_logprobs.raw_logits;
    if (raw_logits_override.defined()) {
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.dim() == 2,
                                "MTP raw logits override must be 2-D, got dim=%ld",
                                raw_logits_override.dim());
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.sizes() == target_logprobs.raw_logits.sizes(),
                                "MTP raw logits override shape must match captured rows");
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.device() == target_logprobs.raw_logits.device(),
                                "MTP raw logits override device must match captured rows");
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.scalar_type() == target_logprobs.raw_logits.scalar_type(),
                                "MTP raw logits override dtype must match captured rows");
    }

    // A failed sampler row or an unused speculative tail slot may contain -1
    // or an otherwise uninitialized token ID. Gather must still remain device
    // safe; downstream success/accept-length handling retains the original IDs
    // and decides whether the row is emitted or reported as an error.
    auto safe_flattened_ids = flattened_ids.clamp(/*min=*/0, /*max=*/raw_logits.size(1) - 1);
    auto selected_logits    = raw_logits.gather(/*dim=*/1, safe_flattened_ids.unsqueeze(1)).squeeze(1);
    target_logprobs.token_logprobs =
        (selected_logits.to(torch::kFloat32) - target_logprobs.row_max) - target_logprobs.row_shifted_logsumexp;
    target_logprobs.top_logprobs =
        (target_logprobs.top_logits.to(torch::kFloat32) - target_logprobs.row_max.unsqueeze(1))
        - target_logprobs.row_shifted_logsumexp.unsqueeze(1);

    // Do not let async bookkeeping extend the lifetime of the full LM-head
    // output. From this point onward the payload is O(requested_rows * K).
    target_logprobs.raw_logits                   = torch::Tensor();
    target_logprobs.row_max                      = torch::Tensor();
    target_logprobs.row_shifted_logsumexp        = torch::Tensor();
    target_logprobs.top_logits                   = torch::Tensor();
    target_logprobs.source_row_indices           = torch::Tensor();
    target_logprobs.retains_full_lm_head_storage = false;
    RTP_LLM_CHECK(target_logprobs.finalized());
}

void finalizeSelectedMtpTargetLogprobs(MtpTargetLogprobs&          target_logprobs,
                                       const torch::Tensor&        emitted_token_ids,
                                       const std::vector<int64_t>& selected_dense_row_indices) {
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.defined(), "cannot finalize undefined MTP target logprobs");
    RTP_LLM_CHECK_WITH_INFO(!target_logprobs.finalized(), "MTP target logprobs were finalized more than once");
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    RTP_LLM_CHECK(!target_logprobs.row_max.defined());
    RTP_LLM_CHECK(!target_logprobs.row_shifted_logsumexp.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logits.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logprob_token_ids.defined());
    RTP_LLM_CHECK(emitted_token_ids.defined());

    // A decode packet may contain only reasoning tokens.  Treat that as a
    // successfully finalized empty payload: no logsumexp/top-k kernel is
    // launched and, crucially, the zero-copy raw LM-head owner is released as
    // soon as rejection sampling has finished with it.
    if (selected_dense_row_indices.empty()) {
        const int64_t top_k            = target_logprobs.requested_top_logprobs;
        auto          fp32_options     = target_logprobs.raw_logits.options().dtype(torch::kFloat32);
        target_logprobs.token_logprobs = torch::empty({0}, fp32_options);
        target_logprobs.top_logprob_token_ids =
            torch::empty({0, top_k}, target_logprobs.raw_logits.options().dtype(torch::kInt32));
        target_logprobs.top_logprobs                 = torch::empty({0, top_k}, fp32_options);
        target_logprobs.raw_logits                   = torch::Tensor();
        target_logprobs.source_row_indices           = torch::Tensor();
        target_logprobs.retains_full_lm_head_storage = false;
        RTP_LLM_CHECK(target_logprobs.finalized());
        return;
    }

    // raw_logits may already contain only the requesting streams. Align the
    // dense emitted-token matrix to that compact capture first, then translate
    // final accepted dense rows to compact raw rows. The fused CUDA kernel can
    // continue indexing both tensors with one compact-row vector.
    auto compact_emitted_token_ids  = alignMtpEmittedTokenIdsToCapturedRows(target_logprobs, emitted_token_ids);
    auto compact_source_row_indices = mapDenseMtpLogprobRowsToCapturedRows(target_logprobs, selected_dense_row_indices);

#if USING_CUDA
    if (target_logprobs.raw_logits.is_cuda()) {
        auto row_indices = materializeMtpTargetLogprobRowIndices(target_logprobs, compact_source_row_indices);
        RTP_LLM_CHECK_WITH_INFO(compact_emitted_token_ids.is_cuda(),
                                "CUDA MTP target logits require CUDA emitted token IDs");

        const int64_t selected_rows    = row_indices.numel();
        const int64_t top_k            = target_logprobs.requested_top_logprobs;
        auto          fp32_options     = target_logprobs.raw_logits.options().dtype(torch::kFloat32);
        target_logprobs.token_logprobs = torch::empty({selected_rows}, fp32_options);
        target_logprobs.top_logprob_token_ids =
            torch::empty({selected_rows, top_k}, target_logprobs.raw_logits.options().dtype(torch::kInt32));
        target_logprobs.top_logprobs = torch::empty({selected_rows, top_k}, fp32_options);

        // These tensors were produced on the main compute stream and are read
        // by the bookkeeping stream. Record that use before dropping the raw
        // owner so the caching allocator cannot recycle either input early.
        recordSpecTensorUseOnCurrentStream(target_logprobs.raw_logits);
        recordSpecTensorUseOnCurrentStream(compact_emitted_token_ids);
        invokeMtpSelectedRowLogProbs(target_logprobs.raw_logits,
                                     row_indices,
                                     compact_emitted_token_ids,
                                     target_logprobs.token_logprobs,
                                     target_logprobs.top_logprob_token_ids,
                                     target_logprobs.top_logprobs,
                                     top_k,
                                     cuda_graph::graphGetCurrentStream().stream());

        // The fused kernel reads selected source rows directly. No [R,V]
        // index_select or full-vocabulary probability tensor is materialized.
        target_logprobs.raw_logits                   = torch::Tensor();
        target_logprobs.source_row_indices           = torch::Tensor();
        target_logprobs.retains_full_lm_head_storage = false;
        RTP_LLM_CHECK(target_logprobs.finalized());
        return;
    }
#endif

    // CPU-only tests/non-CUDA builds use the simple reference implementation;
    // production CUDA decode takes the indexed fused path above.
    const bool selected_every_captured_row =
        isIdentityMtpTargetLogprobRows(compact_source_row_indices, target_logprobs.raw_logits.size(0));
    selectMtpTargetLogprobRows(target_logprobs, compact_source_row_indices);
    computeMtpTargetLogprobRowStatistics(target_logprobs);
    if (selected_every_captured_row) {
        // selectMtpTargetLogprobRows intentionally preserves the capture-time
        // mapping on an identity selection. The token IDs are already aligned
        // to compact raw rows, so finalization must consume them directly.
        target_logprobs.source_row_indices = torch::Tensor();
    }
    finalizeMtpTargetLogprobs(target_logprobs, compact_emitted_token_ids);
}

torch::Tensor reshapeMtpTargetAllProbs(const torch::Tensor& all_probs,
                                       int64_t              batch_size,
                                       int64_t              positions_per_batch,
                                       int64_t              logits_width) {
    RTP_LLM_CHECK(all_probs.defined());
    RTP_LLM_CHECK(batch_size > 0);
    RTP_LLM_CHECK(positions_per_batch > 0);
    RTP_LLM_CHECK(logits_width > 0);
    RTP_LLM_CHECK_WITH_INFO(all_probs.numel() == batch_size * positions_per_batch * logits_width,
                            "MTP target all_probs layout mismatch: numel=%ld, batch=%ld, positions=%ld, width=%ld",
                            all_probs.numel(),
                            batch_size,
                            positions_per_batch,
                            logits_width);
    return all_probs.reshape({batch_size, positions_per_batch, logits_width});
}

void MtpExecutor::notifyStop() {
    stop_requested_.store(true, std::memory_order_release);
}

bool MtpExecutor::shouldSkipFakeStreamForStop(const GptModelInputs& model_input, const char* phase) const {
    // A fake rank is still a mandatory participant in the DP/EP MegaMoE
    // collective sequence. Never change the phases of a step that has already
    // started; NormalEngine stops the next step and joins this one.
    (void)model_input;
    (void)phase;
    return false;
}

bool MtpExecutor::isTpRank0() const {
    return tp_rank_ == 0;
}

std::vector<int64_t> MtpExecutor::adaptiveRequestIds(const StreamGroups& groups) {
    for (auto it = adaptive_request_ids_.begin(); it != adaptive_request_ids_.end();) {
        it = it->first.expired() ? adaptive_request_ids_.erase(it) : std::next(it);
    }
    std::vector<int64_t> ids;
    for (const auto& stream : groups.allStreams()) {
        auto [it, inserted] = adaptive_request_ids_.try_emplace(stream, adaptive_next_request_id_);
        if (inserted) {
            ++adaptive_next_request_id_;
        }
        ids.push_back(it->second);
    }
    return ids;
}

void MtpExecutor::adaptivePredict(const StreamGroups& groups, int step, const torch::Tensor& logits) {
    if (!adaptive_session_ || warm_up_ || groups.allStreams().empty()) {
        return;
    }
    for (const auto& stream : groups.allStreams()) {
        if (stream->isFakeStream()) {
            return;
        }
    }
    py::gil_scoped_acquire gil;
    adaptive_session_->attr("predict")(adaptiveRequestIds(groups), step, logits);
}

void MtpExecutor::maybeOverrideLastHiddenWithMtpBuffer(GptModelInputs& model_input,
                                                       ModelBase&      source,
                                                       bool            request_actual_rows) {
    if (!model_input.combo_tokens.defined() || model_input.combo_tokens.numel() == 0) {
        return;
    }
    const auto mtp_hidden_rows = request_actual_rows ? -1 : model_input.combo_tokens.numel();
    auto       pre_hc          = source.getMtpTargetHiddenStates(mtp_hidden_rows);
    if (!pre_hc.defined() || pre_hc.numel() == 0) {
        RTP_LLM_CHECK_WITH_INFO(!request_actual_rows || model_input.last_hidden_states.defined(),
                                "CP MTP hidden buffer must contain local rows before draft prefill");
        return;
    }
    model_input.last_hidden_states = pre_hc;
}

void MtpExecutor::maybeOverrideLastHiddenWithMtpBuffer(GptModelOutputs& model_output, ModelBase& source) {
    if (!model_output.all_hidden_states.defined() || model_output.all_hidden_states.size(0) == 0) {
        return;
    }
    auto pre_hc = source.getMtpTargetHiddenStates(model_output.all_hidden_states.size(0));
    if (!pre_hc.defined() || pre_hc.numel() == 0) {
        return;
    }
    model_output.all_hidden_states = pre_hc;
}

bool MtpExecutor::useDeviceInput() const {
    static const bool logged = []() {
        logCachedEnvFlag(kMtpDeviceInputFlag);
        return true;
    }();
    (void)logged;
    return kMtpDeviceInputFlag.on;
}

bool MtpExecutor::checkDeviceInput() const {
    static const bool logged = []() {
        logCachedEnvFlag(kMtpDeviceInputCheckFlag);
        return true;
    }();
    (void)logged;
    return kMtpDeviceInputCheckFlag.on;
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
        metrics_accept_len_ready_event_->synchronize();
    }

    snapshot.total_accept_len        = metrics_accept_len_sum_cpu_.item<int64_t>();
    snapshot.total_stream_num        = metrics_accept_len_stream_num_;
    snapshot.total_propose_token_num = metrics_accept_len_propose_token_num_;
    snapshot.total_verify_draft_token_num = metrics_accept_len_verify_token_num_;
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
    metrics_accept_len_verify_token_num_  = -1;
    return snapshot;
}

void MtpExecutor::stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                        torch::Event&        accept_len_ready_event,
                                        size_t               stream_count,
                                        std::vector<int32_t> row_priorities,
                                        const torch::Tensor& prepared_rows,
                                        const torch::Tensor& prepared_total) {
    if (!accept_len.defined()) {
        return;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_accept_len_metrics)");
    metrics_accept_len_stream_num_        = static_cast<int64_t>(stream_count);
    metrics_accept_len_propose_token_num_ = static_cast<int64_t>(stream_count * propose_step_);
    metrics_accept_len_verify_token_num_  = -1;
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
    bool fused_metrics = prepared_rows.defined() && prepared_total.defined();
    if (fused_metrics) {
        RTP_LLM_CHECK(prepared_rows.device() == accept_len.device() && prepared_total.device() == accept_len.device()
                      && prepared_rows.scalar_type() == torch::kInt64 && prepared_total.scalar_type() == torch::kInt64
                      && prepared_rows.numel() == accept_len.numel() && prepared_total.numel() == 1);
        // Retain tensors until the existing metrics-stream D2H event completes.
        metrics_accept_len_rows_gpu_ = prepared_rows;
        metrics_accept_len_sum_gpu_  = prepared_total;
    }
#if USING_CUDA
    fused_metrics = fused_metrics
                    || (mtpFusionEnabled()
                        && tryMtpAcceptMetrics(accept_len,
                                               metrics_accept_len_rows_gpu_,
                                               metrics_accept_len_sum_gpu_,
                                               cuda_graph::graphGetCurrentStream().stream()));
#endif
    if (!fused_metrics) {
        metrics_accept_len_rows_gpu_ = accept_len.to(torch::kInt64).flatten().contiguous();
        metrics_accept_len_sum_gpu_  = metrics_accept_len_rows_gpu_.sum().reshape({1});
    }
    metrics_accept_len_sum_cpu_ =
        torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    metrics_accept_len_sum_cpu_.copy_(metrics_accept_len_sum_gpu_, /*non_blocking=*/true);
    // Stage the per-stream rows in the same tiny D2H window; consume-side
    // priority bucketing keeps tagged TPS sums equal to the untagged total.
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

static std::shared_ptr<NormalGenerateStream> makeFakeStream(int                    max_new_tokens,
                                                            size_t                 reserved_blocks,
                                                            const ModelConfig&     model_config,
                                                            const RuntimeConfig&   runtime_config,
                                                            const ResourceContext& resource_context) {
    std::shared_ptr<GenerateInput> fake_input   = std::make_shared<GenerateInput>();
    fake_input->input_ids                       = torch::zeros({1}, torch::kInt32);
    fake_input->generate_config                 = std::make_shared<GenerateConfig>();
    fake_input->generate_config->max_new_tokens = max_new_tokens;
    fake_input->generate_config->top_k          = 1;
    fake_input->begin_time_us                   = autil::TimeUtility::currentTimeInMicroSeconds();
    fake_input->fake_query                      = true;

    auto fake_stream = std::make_shared<NormalGenerateStream>(
        fake_input, model_config, runtime_config, resource_context, nullptr, max_new_tokens);
    fake_stream->setIsFakeStream(true);
    fake_stream->setMetricsReporter(nullptr);
    fake_stream->fakeInitKVBlock(reserved_blocks);

    return fake_stream;
}

#if USING_CUDA
static void fillMtpBuffers(std::initializer_list<std::pair<const torch::Tensor*, int32_t>> buffers) {
    CudaGraphPrepareFillParams params;
    for (const auto& item : buffers) {
        const auto bytes = item.first->numel() * item.first->element_size();
        RTP_LLM_CHECK_WITH_INFO(bytes % 4 == 0, "MTP initialization requires word-aligned tensor sizes");
        params.regions[params.region_count++] = {
            reinterpret_cast<int32_t*>(item.first->data_ptr()), static_cast<int64_t>(bytes / 4), item.second};
    }
    invokeCudaGraphPrepareFill(params, cuda_graph::graphGetCurrentStream().stream());
}
#endif

static SpeculativeExecutorStreamOutputPtr makeFakeSPOutputBuffer(
    DataType data_type, size_t hidden_size, size_t vocab_size, size_t propose_step, bool defer_initialization = false) {
    auto       sp_buffer = std::make_shared<SpeculativeExecutorStreamOutput>();
    const bool fused = mtpFusionEnabled() && (hidden_size * c10::elementSize(dataTypeToTorchType(data_type))) % 4 == 0;
    const auto hidden_options     = torch::TensorOptions().dtype(dataTypeToTorchType(data_type)).device(torch::kCUDA);
    const auto float_options      = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    const auto cuda_i32           = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    sp_buffer->hidden_states      = fused ? torch::empty({1, (int64_t)hidden_size}, hidden_options) :
                                            torch::zeros({1, (int64_t)hidden_size}, hidden_options);
    sp_buffer->all_probs          = fused ? torch::empty({1, (int64_t)vocab_size}, float_options) :
                                            torch::zeros({1, (int64_t)vocab_size}, float_options);
    sp_buffer->propose_step       = propose_step;
    sp_buffer->tokens             = torch::zeros({1, 2}, torch::kInt32);
    sp_buffer->target_token_gpu   = fused ? torch::empty({1}, cuda_i32) : torch::zeros({1}, cuda_i32);
    sp_buffer->propose_tokens_gpu = fused ? torch::empty({1}, cuda_i32) : torch::zeros({1}, cuda_i32);
#if USING_CUDA
    if (fused && !defer_initialization) {
        fillMtpBuffers({{&sp_buffer->hidden_states, 0},
                        {&sp_buffer->all_probs, 0},
                        {&sp_buffer->target_token_gpu, 0},
                        {&sp_buffer->propose_tokens_gpu, 0}});
    }
#endif
    return sp_buffer;
}

static size_t mtpHiddenSize(const ModelConfig& model_config) {
    // Match vLLM's MTP hand-off contract: only DeepSeek V4, identified by its
    // layer compression schedule, consumes the wide pre-hc_head residual.
    const int64_t hc_mult = model_config.attn_config.layer_compress_ratios.empty() ? 1 : model_config.hc_mult;
    return model_config.hidden_size * hc_mult;
}

bool MtpExecutor::supportsForwardOverlapHiddenState(const ModelConfig& target, const ModelConfig& draft) {
    if (target.hc_mult == 1) {
        return true;
    }
    // HY4 returns post-iHC [T, H]; PyWrappedModel clones graph outputs before hand-off.
    return target.model_type == "hy_v4" && draft.model_type == "hy_v4_mtp"
           && mtpHiddenSize(target) == target.hidden_size && draft.hidden_size == target.hidden_size
           && draft.hc_mult == 1;
}

static void ensureSpOutputTokenGpuMirrors(const SpeculativeExecutorStreamOutputPtr& sp_buffer) {
    // Mirrors should already be device-resident from the buffer's construction
    // site (MtpExecutor::prepareStreams + makeFakeSPOutputBuffer). Only the
    // legacy P2P-injection path (StreamCacheResource::applyP2PSideChannel) and
    // dispatchDecodeAsync intentionally replace them with values from a payload.
    // This function exists as a defensive fallback for older paths; it should be
    // a no-op in steady-state and never trigger an H2D sync.
    if (!sp_buffer || !sp_buffer->tokens.defined() || sp_buffer->tokens.numel() < 2) {
        return;
    }
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    if (!sp_buffer->target_token_gpu.defined() || !sp_buffer->target_token_gpu.is_cuda()) {
        sp_buffer->target_token_gpu = torch::zeros({1}, cuda_i32);
    }
    if (!sp_buffer->propose_tokens_gpu.defined() || !sp_buffer->propose_tokens_gpu.is_cuda()) {
        sp_buffer->propose_tokens_gpu = torch::zeros({1}, cuda_i32);
    }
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
                                                         int                    vocab_size) {
    auto fake_stream =
        makeFakeStream(max_new_tokens, 1 + max_new_tokens, model_config, runtime_config, resource_context);

    // The fake buffer follows the draft hand-off: compressed DSv4 retains
    // hc_mult streams; HY4 hands off the single stream after hc_head.
    const auto fake_hidden_size = mtpHiddenSize(model_config);
    const bool fused_init =
        mtpFusionEnabled()
        && (fake_hidden_size * c10::elementSize(dataTypeToTorchType(model_config.data_type))) % 4 == 0;
    auto sp_buffer = makeFakeSPOutputBuffer(
        model_config.data_type, fake_hidden_size, model_config.vocab_size, max_new_tokens, fused_init);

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
    auto accept_len_gpu     = fused_init ? torch::empty({1}, int32_gpu) : torch::ones({1}, int32_gpu);
    auto accept_tokens_gpu  = fused_init ? torch::empty({1, max_new_tokens + 1}, int32_gpu) :
                                           torch::zeros({1, max_new_tokens + 1}, int32_gpu);
    auto next_seq_len_gpu   = fused_init ? torch::empty({1}, int32_gpu) : torch::ones({1}, int32_gpu) + 1;
    auto propose_tokens_gpu = fused_init ? torch::empty({1, 1}, int32_gpu) : torch::zeros({1, 1}, int32_gpu);
#if USING_CUDA
    if (fused_init) {
        fillMtpBuffers({{&sp_buffer->hidden_states, 0},
                        {&sp_buffer->all_probs, 0},
                        {&sp_buffer->target_token_gpu, 0},
                        {&sp_buffer->propose_tokens_gpu, 0},
                        {&accept_len_gpu, 1},
                        {&accept_tokens_gpu, 0},
                        {&next_seq_len_gpu, 2},
                        {&propose_tokens_gpu, 0}});
    }
#endif

    fake_stream->setMtpAsyncDeviceState(GenerateStream::MtpAsyncDeviceState{
        .epoch                  = 0,
        .accept_len_gpu         = std::move(accept_len_gpu),
        .accept_tokens_gpu      = std::move(accept_tokens_gpu),
        .next_seq_len_gpu       = std::move(next_seq_len_gpu),
        .propose_tokens_gpu     = std::move(propose_tokens_gpu),
        .last_hidden_states_gpu = sp_buffer->hidden_states,
        .draft_all_probs_gpu    = sp_buffer->all_probs,
        .last_real_seq_len      = seq_len,
        .next_real_seq_len      = seq_len,
    });

    return fake_stream;
}

// A forward can outlive the previous CPU update which finishes its request.
// Retain its KV until the compute stream has finished using it, including on
// exceptions. Normal completion transfers this owner to the bookkeeping worker.
struct MtpExecutor::MtpForwardClaims {
    std::list<GenerateStreamPtr>  streams;
    torch::Stream                 compute_stream = cuda_graph::graphGetCurrentStream();
    std::shared_ptr<torch::Event> done;
    bool                          submitted = false;

    ~MtpForwardClaims() {
        if (submitted) {
            try {
                if (!done) {
                    done = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                    done->record(compute_stream);
                }
                done->synchronize();
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("MTP forward completion failed during KV release: %s", e.what());
                try {
                    compute_stream.synchronize();
                } catch (...) {
                    // Without GPU completion proof these KV blocks cannot be
                    // reused safely. Do not let a failed CUDA context continue.
                    RTP_LLM_LOG_ERROR("MTP compute stream could not drain before KV release");
                    std::terminate();
                }
            }
        }
        for (const auto& stream : streams) {
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    }
};

MtpExecutor::MtpExecutor(const EngineInitParams&                        params,
                         std::unique_ptr<ProposeModelEngineInitParams>& propose_params,
                         const std::shared_ptr<KVCacheManager>&         cache_manager,
                         MlaOpsType                                     mla_ops_type,
                         int32_t                                        kv_cache_group_num,
                         const std::vector<int32_t>&                    kv_cache_layer_to_group,
                         bool                                           warm_up,
                         CacheStatusSnapshotRefreshCallback             cache_status_snapshot_refresh_callback,
                         std::function<void()>                          profile_step_start,
                         std::function<void()>                          profile_step_finish):
    Executor(),
    cache_manager_(cache_manager),
    metrics_reporter_(warm_up ? nullptr : params.metrics_reporter),
    tps_reporter_(MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr)),
    warm_up_(warm_up),
    role_type_(params.pd_sep_config.role_type),
    cache_status_snapshot_refresh_callback_(std::move(cache_status_snapshot_refresh_callback)),
    profile_step_start_(std::move(profile_step_start)),
    profile_step_finish_(std::move(profile_step_finish)),
    dspark_cache_store_sync_stream_(cuda_graph::graphGetStreamFromPool(true)),
    collect_metrics_stream_(cuda_graph::graphGetStreamFromPool(true)),
    // These runners intentionally do not inherit PyTorch profiler TLS from the
    // engine loop. Kineto callbacks are thread-affine; propagating an active
    // profiling state to async MTP worker threads can crash while perf timelines
    // are being recorded.
    target_verify_prepare_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    draft_prefill_prepare_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    // REBASE CONFLICT CONTEXT(704f3c147): source branch disabled TLS
    // propagation for async MTP workers; new base also has the spec-logits
    // async runner and verifier. Keep all runners and disable TLS propagation
    // for the async workers.
    spec_logits_verify_async_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    spec_logits_verify_runner_(std::make_unique<SpecLogitsVerifyRunner>()),
    // REBASE CONFLICT CONTEXT(518707c73): source branch added a bookkeeping
    // worker to avoid cudaStreamSynchronize in decode prepare. Keep it alongside
    // the new base target/draft prepare and spec-logits async runners.
    // Bookkeeping worker intentionally does not inherit PyTorch profiler TLS from
    // the engine loop. Kineto callbacks are thread-affine; propagating an active
    // profiling state to the worker thread can crash while perf timelines are
    // being recorded.
    spec_bookkeeping_runner_(cuda_graph::graphGetStreamFromPool(true), false) {
    data_type_        = params.model_config_.data_type;
    hidden_size_      = mtpHiddenSize(params.model_config_);
    propose_step_     = propose_params->gen_num_per_circle;
    vocab_size_       = params.model_config_.vocab_size;
    glm5_target_      = params.model_config_.model_type == "glm_5";
    draft_vocab_size_ = propose_params->getEngineInitParams().model_config_.vocab_size;
    const char* adaptive_env = std::getenv("RTP_LLM_ADAPTIVE_VERIFICATION");
    RTP_LLM_CHECK_WITH_INFO(!adaptive_env || std::string(adaptive_env) == "0" || std::string(adaptive_env) == "1",
                            "RTP_LLM_ADAPTIVE_VERIFICATION must be 0 or 1");
    adaptive_verification_ = adaptive_env && std::string(adaptive_env) == "1";

    const auto& draft_engine_params    = propose_params->getEngineInitParams();
    const auto& draft_model_config     = draft_engine_params.model_config_;
    is_dspark_                         = propose_params->sp_type == SP_TYPE_DSPARK;
    dspark_prefill_commit_only_        = is_dspark_ && role_type_ == RoleType::PREFILL;
    dspark_confidence_mode_            = params.sp_config.sp_dspark_confidence_mode;
    dspark_confidence_bf16_output_     = draft_model_config.model_type == "glm_53_dspark";
    dspark_confidence_temperature_     = params.sp_config.sp_dspark_confidence_temperature;
    dspark_verify_budget_              = params.sp_config.sp_dspark_verify_budget;
    dspark_draft_rows_by_batch_        = params.sp_config.sp_dspark_draft_rows_by_batch;
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_verify_mode == "dense"
                                || params.sp_config.sp_dspark_verify_mode == "packed",
                            "DSpARK verify mode must be dense or packed");
    const bool packed_verify_requested = params.sp_config.sp_dspark_verify_mode == "packed";
    // P seeds draft features but never verifies proposals. Keep the declared
    // P/D configuration (and remote cache identity) while disabling that work.
    dspark_packed_verify_ = packed_verify_requested && !dspark_prefill_commit_only_;
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || dspark_confidence_mode_ == "observe"
                                || dspark_confidence_mode_ == "bounded",
                            "Invalid DSpARK confidence mode");
    const bool dspark_confidence_pair_supported =
        is_dspark_
        && (params.model_config_.model_type == "deepseek_v41"
            || (params.model_config_.model_type == "glm_5" && draft_model_config.model_type == "glm_53_dspark"));
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || dspark_confidence_pair_supported,
                            "DSpARK confidence requires a DeepSeek V4.1 or GLM 5.3 target/draft pair");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || params.sp_config.sp_dspark_sample_from_anchor,
                            "DSpARK confidence requires sampling from anchor");
    RTP_LLM_CHECK_WITH_INFO(std::isfinite(dspark_confidence_temperature_) && dspark_confidence_temperature_ > 0,
                            "DSpARK confidence temperature must be positive and finite");
    RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ == -1
                                || (std::isfinite(dspark_verify_budget_) && dspark_verify_budget_ >= 0
                                    && dspark_verify_budget_ <= propose_step_),
                            "DSpARK verify budget must be -1 or between 0 and gamma");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "bounded" || dspark_verify_budget_ == -1,
                            "DSpARK verify budget requires bounded confidence mode");
    RTP_LLM_CHECK_WITH_INFO(!packed_verify_requested
                                || (dspark_confidence_pair_supported
                                    && (dspark_prefill_commit_only_
                                        || (role_type_ == RoleType::DECODE && params.parallelism_config.tp_size == 1))
                                    && dspark_confidence_mode_ == "bounded" && dspark_verify_budget_ >= 0),
                            "Packed DSpARK configuration requires DeepSeek V4.1 or GLM 5.3 bounded confidence, "
                            "a commit-only Prefill or TP=1 Decode role, "
                            "and an explicit nonnegative verification budget");
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_verify_budget_mode == "fixed"
                                || params.sp_config.sp_dspark_verify_budget_mode == "adaptive",
                            "DSpARK verification budget mode must be fixed or adaptive");
    if (params.sp_config.sp_dspark_verify_budget_mode == "adaptive") {
        RTP_LLM_CHECK_WITH_INFO(packed_verify_requested && dspark_confidence_mode_ == "bounded"
                                    && dspark_verify_budget_ >= 0,
                                "Adaptive DSpARK budgets require bounded packed verification and a nonnegative "
                                "cold-start budget");
        RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ == std::floor(dspark_verify_budget_),
                                "Adaptive DSpARK budgets require an integer cold-start budget");
        if (!dspark_prefill_commit_only_) {
            dspark_adaptive_budget_ = std::make_unique<speculative::DSparkAdaptiveBudget>(
                static_cast<int>(propose_step_), static_cast<int>(dspark_verify_budget_));
        }
    }
    if (packed_verify_requested && dspark_prefill_commit_only_) {
        RTP_LLM_LOG_INFO("DSpARK PREFILL keeps declared packed cache identity; proposal verification stays disabled");
    }

    RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || !adaptive_verification_,
                            "DSpark cannot use the ordinary MTP adaptive verification session");
    RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || (propose_step_ > 0 && params.sp_config.sp_dspark_mask_token_id >= 0),
                            "DSpark requires a positive proposal width and mask token");
    if (is_dspark_ && params.parallelism_config.tp_size > 1) {
        dspark_cache_store_status_ =
            torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }
    const bool  has_python_draft_model = !params.py_sp_model.is_none();
    const bool  python_draft_share_capable =
        kMtpIndexerShareFlag.on && has_python_draft_model && pythonDraftSupportsMtpIndexerShare(params.py_sp_model);
    const bool context_parallel_enabled = params.parallelism_config.prefill_cp_config.is_enabled()
                                          || draft_engine_params.parallelism_config.prefill_cp_config.is_enabled();
    mtp_indexer_share_enabled_ =
        !adaptive_verification_ && kMtpIndexerShareFlag.on && python_draft_share_capable
        && params.hw_kernel_config.enable_cuda_graph && !params.device_resource_config.enable_layer_micro_batch
        && !context_parallel_enabled && draft_model_config.index_share_for_mtp_iteration
        && draft_model_config.num_layers == 1 && draft_model_config.attn_config.indexer_topk > 0 && propose_step_ >= 3;
    mtp_indexer_topk_ = draft_model_config.attn_config.indexer_topk;
    // Forward overlap consumes per-request MTP GPU state, independently of
    // indexer sharing (including GLM-5.1 models without an indexer). Preserve
    // the supported execution layout and model-specific hidden-state contract.
    forward_overlap_supported_ = has_python_draft_model && params.hw_kernel_config.enable_cuda_graph
                                 && !params.device_resource_config.enable_layer_micro_batch && !context_parallel_enabled
                                 && draft_model_config.num_layers == 1 && propose_step_ >= 1
                                 && supportsForwardOverlapHiddenState(params.model_config_, draft_model_config);
    RTP_LLM_LOG_INFO(
        "[MTP indexer share] enabled=%d %s=%s model_capability=%d python_draft=%d python_api_capability=%d "
        "layer_micro_batch=%d context_parallel=%d layers=%ld topk=%ld propose_step=%zu",
        static_cast<int>(mtp_indexer_share_enabled_),
        kMtpIndexerShareFlag.env_name,
        kMtpIndexerShareFlag.value.c_str(),
        static_cast<int>(draft_model_config.index_share_for_mtp_iteration),
        static_cast<int>(has_python_draft_model),
        static_cast<int>(python_draft_share_capable),
        params.device_resource_config.enable_layer_micro_batch,
        static_cast<int>(context_parallel_enabled),
        draft_model_config.num_layers,
        draft_model_config.attn_config.indexer_topk,
        propose_step_);

    RTP_LLM_LOG_INFO("[speculative decoding] vocab_size_ = %d, draft_vocab_size_ = %d", vocab_size_, draft_vocab_size_);

    enable_detail_log_  = params.profiling_debug_logging_config.enable_detail_log;
    tp_rank_            = params.parallelism_config.tp_rank;
    parallelism_config_ = params.parallelism_config;
    if (adaptive_verification_ && !warm_up_ && isTpRank0()) {
        py::gil_scoped_acquire gil;
        auto                   session = py::module_::import("rtp_llm.models_py.sampling.adaptive_session")
                           .attr("create_session")(params.concurrency_config.concurrency_limit, propose_step_, "cuda");
        adaptive_session_ = std::shared_ptr<py::object>(new py::object(std::move(session)), [](py::object* value) {
            py::gil_scoped_acquire gil;
            delete value;
        });
    }
    RTP_LLM_LOG_INFO(
        "[adaptive-verify] enabled=%d; fixed verification when disabled; indexer sharing disabled when enabled",
        adaptive_verification_);
    RTP_LLM_LOG_INFO("enable_detail_log_ = %d, tp_rank_ = %d", enable_detail_log_, tp_rank_);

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
                                             params.parallelism_config.ep_rank,
                                             params.parallelism_config.ep_size,
                                             params.parallelism_config.world_size,
                                             params.py_eplb,
                                             moe_weight_type,
                                             params.model_config_.quant_algo,
                                             metrics_reporter_,
                                             params.eplb_config);
    }

    sampler_.reset(new Sampler(SamplerInitParams{params.model_config_.model_type, params.model_config_.vocab_size}));
    RTP_LLM_CHECK_WITH_INFO(
        !adaptive_verification_ || supportsDeferredRejectionSampling(),
        "adaptive verification requires RTP_LLM_USE_VLLM_REJECTION_SAMPLING=1 and an available logits sampler");

    // Optional per-layer cache buffers from KVCacheManager::allLayerCacheBase().
    std::optional<CacheLayerLayout> kv_cache_layer_layout = std::nullopt;
    if (cache_manager && cache_manager->cacheConfig().groupNums() > 1) {
        kv_cache_layer_layout = cache_manager->allLayerCacheBase();
    }

    // Warmup runs MtpExecutor before CacheManager is wired up — guard every
    // cache_manager-> call here so the executor can construct with a null
    // handle. PyWrappedModel's own kernel_tokens_per_block check trips
    // loudly downstream when tokens_per_block stays 0, so we do not need a
    // soft fallback to attn_config here.
    CacheLayerLayout target_cache_layer_layout{};
    CacheLayerLayout draft_cache_layer_layout{};
    if (cache_manager) {
        target_cache_layer_layout = cache_manager->getMainModelCacheLayerLayout();
        draft_cache_layer_layout  = cache_manager->getMTPModuleCacheLayerLayout(0);
    }

    // CacheConfig is the single source of truth for tokens_per_block /
    // kernel_tokens_per_block (DSV4 promotes physical to 256 while
    // attn_config still reflects the 64-token CLI flag). Zero-init the
    // warmup sentinel so PyWrappedModel's >0 check catches mis-propagation
    // (CacheConfig default is 1, not 0).
    CacheConfig warmup_sentinel;
    warmup_sentinel.seq_size_per_block        = 0;
    warmup_sentinel.kernel_seq_size_per_block = 0;
    const auto& target_cache_config           = cache_manager ? cache_manager->cacheConfig() : warmup_sentinel;
    const auto& draft_cache_config = cache_manager ? cache_manager->getMTPModuleCacheConfig(0) : warmup_sentinel;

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
         params.device_resource_config,
         mla_ops_type,
         params.model_config_.max_seq_len,
         params.model_config_.hidden_size,
         static_cast<size_t>(target_cache_config.seq_size_per_block),
         static_cast<size_t>(target_cache_config.kernel_seq_size_per_block),
         kv_cache_group_num,
         kv_cache_layer_to_group,
         cache_manager,
         params.model_config_.hc_mult});

    if (params.ffn_disaggregate_config.enable_ffn_disaggregate) {
        RTP_LLM_LOG_INFO("using ffn as service");
        enable_ffn_disaggregate_ = true;
    }

    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(model_init_params,
                                        params.py_model,
                                        false,
                                        true,
                                        target_cache_layer_layout.layer_to_groups,
                                        MtpIndexerRole::NORMAL,
                                        DSparkModelRole::NONE,
                                        dspark_prefill_commit_only_));
    }

    is_linear_attention_model_ = target_cache_config.linear_group_num > 0;
    RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || !is_linear_attention_model_, "DSpark requires paged KV attention");
    RTP_LLM_CHECK_WITH_INFO(!adaptive_verification_ || !is_linear_attention_model_,
                            "adaptive verification requires paged KV attention, not linear attention");
    batch_stream_processor_.reset(new MtpBatchStreamProcessor(params.model_config_,
                                                              params.pd_sep_config,
                                                              params.profiling_debug_logging_config,
                                                              target_cache_config,
                                                              params.sp_config,
                                                              warm_up_));

    LogitsProcessorFactory::init(params.model_config_.ckpt_path,
                                 params.sp_config.tree_decode_config,
                                 params.grammar_config,
                                 params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr);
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
                                params.device_resource_config,
                                mla_ops_type,
                                mtp_params->model_config_.max_seq_len,
                                mtp_params->model_config_.hidden_size,
                                static_cast<size_t>(draft_cache_config.seq_size_per_block),
                                static_cast<size_t>(draft_cache_config.kernel_seq_size_per_block),
                                kv_cache_group_num,
                                kv_cache_layer_to_group,
                                cache_manager,
                                mtp_params->model_config_.hc_mult});
        if (is_dspark_) {
            RTP_LLM_CHECK_WITH_INFO(!params.py_sp_model.is_none(), "DSpark requires a Python draft model");
            if (dspark_prefill_commit_only_) {
                model_params.hw_kernel_config.enable_cuda_graph = false;
            } else {
                draft_model_.reset(new PyWrappedModel(model_params,
                                                      params.py_sp_model,
                                                      false,
                                                      false,
                                                      draft_cache_layer_layout.layer_to_groups,
                                                      MtpIndexerRole::NORMAL,
                                                      DSparkModelRole::PROPOSE));
            }
            py::object commit_py_model = params.py_sp_model;
            if (!dspark_prefill_commit_only_) {
                py::gil_scoped_acquire gil;
                RTP_LLM_CHECK_WITH_INFO(py::hasattr(params.py_sp_model, "clone_for_cuda_graph"),
                                        "DSpark proposal and commit require independent runtime state");
                commit_py_model = params.py_sp_model.attr("clone_for_cuda_graph")();
            }
            sp_prefill_draft_model_.reset(new PyWrappedModel(model_params,
                                                             commit_py_model,
                                                             false,
                                                             false,
                                                             draft_cache_layer_layout.layer_to_groups,
                                                             MtpIndexerRole::NORMAL,
                                                             DSparkModelRole::COMMIT,
                                                             dspark_prefill_commit_only_));
            if (dspark_prefill_commit_only_) {
                draft_model_ = sp_prefill_draft_model_;
            }
        } else if (!params.py_sp_model.is_none()) {
            RTP_LLM_LOG_INFO("[speculative decoding] using py model");
            draft_model_.reset(
                new PyWrappedModel(model_params,
                                   params.py_sp_model,
                                   false,
                                   false,
                                   draft_cache_layer_layout.layer_to_groups,
                                   mtp_indexer_share_enabled_ ? MtpIndexerRole::REUSE : MtpIndexerRole::NORMAL));
            // Create separate model for speculative prefill with CUDA graph if enabled (from params)
            const bool enable_cuda_graph           = params.hw_kernel_config.enable_cuda_graph;
            const bool disable_sp_prefill_by_env   = kDisableSpPrefillCudaGraphByEnv;
            const bool force_sp_prefill_cuda_graph = kForceSpPrefillCudaGraphByEnv;
            const auto is_mega_moe_strategy        = [](const std::string& strategy) {
                // Both kernels perform ordered EP collectives on their own
                // symmetric arenas; draft clones must follow the same policy.
                return strategy.rfind("mega_moe", 0) == 0 || strategy.rfind("gc_moe", 0) == 0;
            };
            const bool draft_uses_mega_moe = is_mega_moe_strategy(params.moe_config.moe_strategy)
                                             || is_mega_moe_strategy(mtp_params->moe_config.moe_strategy);
            const bool draft_uses_ep_collective =
                params.parallelism_config.ep_size > 1 || mtp_params->parallelism_config.ep_size > 1;
            const bool share_decode_mega_buf = mtp_indexer_share_enabled_ && draft_uses_mega_moe
                                               && draft_uses_ep_collective && params.parallelism_config.world_size > 1;
            const bool disable_sp_prefill_for_mega_moe = draft_uses_mega_moe && draft_uses_ep_collective
                                                         && !force_sp_prefill_cuda_graph && !mtp_indexer_share_enabled_;
            const bool disable_sp_prefill_cuda_graph = disable_sp_prefill_by_env || disable_sp_prefill_for_mega_moe;
            RTP_LLM_CHECK_WITH_INFO(
                !mtp_indexer_share_enabled_ || !disable_sp_prefill_cuda_graph,
                "MTP indexer sharing requires the draft-extend CUDA graph; eager fallback is disabled");
            RTP_LLM_LOG_INFO("[speculative decoding] enable_cuda_graph=%d disable_sp_prefill_cuda_graph=%d "
                             "disable_by_env=%d disable_for_mega_moe=%d force_sp_prefill_cuda_graph=%d "
                             "draft_uses_mega_moe=%d draft_uses_ep_collective=%d share_decode_mega_buf=%d "
                             "(set ENABLE_CUDA_GRAPH=1 when starting server to enable sp_prefill_draft_model_; "
                             "set DISABLE_SP_PREFILL_CUDA_GRAPH=1 to skip the draft prefill CUDA graph capture only; "
                             "set RTP_LLM_FORCE_SP_PREFILL_CUDA_GRAPH=1 for diagnostic replay on GLM5 MegaMoE)",
                             static_cast<int>(enable_cuda_graph),
                             static_cast<int>(disable_sp_prefill_cuda_graph),
                             static_cast<int>(disable_sp_prefill_by_env),
                             static_cast<int>(disable_sp_prefill_for_mega_moe),
                             static_cast<int>(force_sp_prefill_cuda_graph),
                             static_cast<int>(draft_uses_mega_moe),
                             static_cast<int>(draft_uses_ep_collective),
                             static_cast<int>(share_decode_mega_buf));
            if (enable_cuda_graph && !disable_sp_prefill_cuda_graph) {
                RTP_LLM_LOG_INFO(
                    "[speculative decoding] creating separate prefill draft model with CUDA graph support");
                py::object sp_prefill_py_model = params.py_sp_model;
                {
                    py::gil_scoped_acquire gil;
                    if (py::hasattr(params.py_sp_model, "clone_for_cuda_graph")) {
                        try {
                            sp_prefill_py_model = params.py_sp_model.attr("clone_for_cuda_graph")();
                            RTP_LLM_LOG_INFO(
                                "[speculative decoding] cloned py_sp_model for sp_prefill CUDA graph runtime state");
                        } catch (const py::error_already_set& e) {
                            RTP_LLM_LOG_ERROR("[speculative decoding] clone_for_cuda_graph failed:\n%s", e.what());
                            throw;
                        }
                    } else {
                        RTP_LLM_LOG_WARNING(
                            "[speculative decoding] py_sp_model has no clone_for_cuda_graph(); sp_prefill CUDA graph will share Python runtime state with eager draft model");
                    }
                }
                sp_prefill_draft_model_.reset(
                    new PyWrappedModel(model_params,
                                       sp_prefill_py_model,
                                       true,
                                       false,
                                       draft_cache_layer_layout.layer_to_groups,
                                       mtp_indexer_share_enabled_ ? MtpIndexerRole::SEED : MtpIndexerRole::NORMAL));
            }
            if (mtp_indexer_share_enabled_) {
                py::object seed_decode_py_model;
                {
                    py::gil_scoped_acquire gil;
                    RTP_LLM_CHECK_WITH_INFO(py::hasattr(params.py_sp_model, "clone_for_cuda_graph"),
                                            "MTP indexer seed graph requires clone_for_cuda_graph()");
                    seed_decode_py_model =
                        share_decode_mega_buf ?
                            params.py_sp_model.attr("clone_for_cuda_graph")(py::arg("share_mega_buf") = true) :
                            params.py_sp_model.attr("clone_for_cuda_graph")();
                }
                seed_decode_draft_model_.reset(new PyWrappedModel(model_params,
                                                                  seed_decode_py_model,
                                                                  false,
                                                                  false,
                                                                  draft_cache_layer_layout.layer_to_groups,
                                                                  MtpIndexerRole::SEED));
            }
        }
        break;  // NOTE: only support one mtp model now
    }

    target_kv_cache_layer_to_group =
        torch::empty({(int64_t)target_cache_layer_layout.layers_to_kv_buffer_ptrs.size()}, torch::kInt32).pin_memory();
    draft_kv_cache_layer_to_group =
        torch::empty({(int64_t)draft_cache_layer_layout.layers_to_kv_buffer_ptrs.size()}, torch::kInt32).pin_memory();

    memcpy(target_kv_cache_layer_to_group.data_ptr<int>(),
           target_cache_layer_layout.layer_to_groups.data(),
           target_cache_layer_layout.layer_to_groups.size() * sizeof(int));
    memcpy(draft_kv_cache_layer_to_group.data_ptr<int>(),
           draft_cache_layer_layout.layer_to_groups.data(),
           draft_cache_layer_layout.layer_to_groups.size() * sizeof(int));

    const auto& draft_weights = propose_params->getEngineInitParams().gpt_weights;
    d2t_map_                  = draft_model_ ? draft_model_->weights_.d2t_map : draft_weights.d2t_map;
    if (is_dspark_ && !dspark_prefill_commit_only_) {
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
                                    "DSpARK confidence requires weight [1, hidden+markov_rank=%ld]",
                                    expected_dim);
            RTP_LLM_CHECK_WITH_INFO(dspark_confidence_head_.scalar_type() == torch::kBFloat16
                                        || dspark_confidence_head_.scalar_type() == torch::kFloat32,
                                    "DSpARK confidence head weight must be BF16 or FP32");
            dspark_confidence_head_ = dspark_confidence_head_.to(torch::kFloat32).contiguous();
        }
    } else if (dspark_prefill_commit_only_) {
        RTP_LLM_LOG_INFO("[speculative decoding] DSpARK PREFILL commit-only worker: skipping proposal/Markov weights");
    }
    if (forward_overlap_supported_) {
        // The early forward cannot wait for the host gather's token-range
        // validation. Require both samplers' output vocabularies to fit both
        // embeddings, including actual padding, without a token remapping.
        const auto vocab_rows = [](const auto& weight) -> int64_t {
            return weight && weight->kernel.defined() && weight->kernel.dim() == 2 ? weight->kernel.size(0) : -1;
        };
        const auto&   target_weights       = model_->weights_;
        const auto&   actual_draft_weights = draft_model_->weights_;
        const auto    target_vocab         = vocab_rows(target_weights.lm_head);
        const auto    draft_vocab          = vocab_rows(actual_draft_weights.lm_head);
        const int64_t input_vocab  = params.model_config_.input_vocab_size ? params.model_config_.input_vocab_size :
                                                                             params.model_config_.vocab_size;
        forward_overlap_supported_ = target_vocab > 0 && target_vocab == draft_vocab && target_vocab <= input_vocab
                                     && target_vocab <= vocab_rows(target_weights.embedding)
                                     && target_vocab <= vocab_rows(actual_draft_weights.embedding)
                                     && (!d2t_map_.defined() || d2t_map_.numel() == 0);
        RTP_LLM_LOG_INFO("[mtp-forward-overlap] supported=%d target_vocab=%ld draft_vocab=%ld input_vocab=%ld",
                         static_cast<int>(forward_overlap_supported_),
                         target_vocab,
                         draft_vocab,
                         input_vocab);
    }
    speculative_sampler_.reset(new speculative::SpeculativeSampler(d2t_map_, propose_step_));
    if (is_dspark_) {
        dspark_sampler_ = std::make_unique<speculative::DSparkSampler>(d2t_map_, propose_step_);
#if USING_CUDA
        if (!dspark_prefill_commit_only_) {
            if (auto* proposal = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
                const auto logits = proposal->proposalLogitsBuffer();
                dspark_sampler_->prepareDSparkDraftGraphs(logits,
                                                          dspark_markov_w1_,
                                                          dspark_markov_w2_,
                                                          draft_vocab_size_,
                                                          params.hw_kernel_config.decode_capture_batch_sizes);
                if (logits.defined()) {
                    auto sizes = params.hw_kernel_config.decode_capture_batch_sizes;
                    if (sizes.empty())
                        sizes.push_back(logits.size(0) / propose_step_);
                    dspark_sampler_->prepareRejectionGraphs(logits.device(), vocab_size_, sizes);
                }
            }
        }
#endif
    }
    fast_topk_sampler_.reset(new speculative::FastTopKSampler(
        d2t_map_,
        parallelism_config_.tp_size == 1
            && (role_type_ == RoleType::PDFUSION
                || (role_type_ == RoleType::DECODE && params.model_config_.model_type == "glm_5")),
        params.model_config_.model_type == "hy_v4"));

    RTP_LLM_LOG_INFO("[speculative decoding] d2t_map size: %ld", d2t_map_.defined() ? d2t_map_.numel() : 0);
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
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.prefill_step(prefill_stream_size=%zu)", streams.size());

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;
    RtpLLMTokenPSMetricsCollector&  tps_collector      = metrics_collector.tps_collector;

    StreamGroups      stream_groups(streams);
    GptModelInputs    model_input;
    GptModelOutputs   model_output;
    SamplerOutput     sampler_output;
    GptModelOutputs   draft_model_output;
    SamplerOutput     draft_sampler_output;
    torch::Tensor     draft_last_hidden_states;
    MtpTargetLogprobs target_logprobs;

    // placeholder for some tensors
    torch::Tensor                      draft_probs;
    torch::Tensor                      draft_token_ids;
    speculative::FastTopKSamplerOutput fast_topk_sampler_output;
    int64_t                            model_forward_us = 0;

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(gather_model_input)");
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status = batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input                              = std::move(model_input_status.value());
        executor_collector.gather_model_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(tp_sync_input)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run  = streams.empty() && !enable_ffn_disaggregate_;
        tpSyncModelInputs(model_input, parallelism_config_);
        if (model_input.skip_run) {
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    PrefillProgressScope prefill_progress(role_type_ == RoleType::PREFILL && !warm_up_
                                          && PrefillProgressScope::enabled() && hasRealPdPrefillRequest(model_input));
    metrics_collector.not_skip = true;

    // release model input before forward
    ProfileStepGuard profile_guard(profile_step_start_, profile_step_finish_);
    releaseAllModelBuffers();
    mtp::DSparkCacheStoreDrainGuard cache_publication_guard{
        is_dspark_ && !model_input.warmup && model_input.pd_separation, model_.get(), sp_prefill_draft_model_.get()};

    // CP+MTP: PyWrappedModel's CP processor (handleInputs) MUTATES
    // ``model_input.combo_tokens`` and ``model_input.input_lengths`` in
    // place to the rank-local zigzag chunk layout for the target forward.
    // The post-target MTP pipeline (updatePrefillPostDraftModelInput +
    // draft re-CP-slice) needs the FULL/global view, so snapshot both
    // tensors here while they still hold the global sequence and restore
    // on rank 0 before the second tpSync (which then broadcasts the
    // restored full view to every rank for the draft pass).
    const bool    cp_enabled = parallelism_config_.prefill_cp_config.is_enabled();
    torch::Tensor saved_combo_tokens;
    torch::Tensor saved_input_lengths;
    if (cp_enabled) {
        saved_combo_tokens  = toCudaWithHostHold(model_input.combo_tokens, buffer_holder_);
        saved_input_lengths = toCudaWithHostHold(model_input.input_lengths, buffer_holder_);
    }
    const bool saved_need_all_hidden_states = model_input.need_all_hidden_states;
    if (cp_enabled && !is_dspark_) {
        // CP+MTP prefill feeds the target model's per-token hidden states into
        // the draft model after updatePrefillPostDraftModelInput(). The regular
        // CP fast path may return only lm_output_indexes rows when neither
        // logits nor hidden dumps need the full sequence; that leaves
        // last_hidden_states as [batch, hidden] while combo_tokens remains full
        // length and the next CP split rejects the shape. Force the target pass
        // to materialize full hidden rows for this hand-off, then restore the
        // caller's flag before sampler/dispatch logic observes it.
        model_input.need_all_hidden_states = true;
    }

    // target model prefill
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_forward)");
        maybePrintModelInput(model_input, "prefill target model");
        int64_t start_time_us               = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.kv_cache_layer_to_group = target_kv_cache_layer_to_group;
        model_output                        = std::move(model_->forward(model_input));
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    if (cache_status_snapshot_refresh_callback_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(request_cache_status_snapshot)");
        cache_status_snapshot_refresh_callback_(streams);
    }
    model_input.need_all_hidden_states = saved_need_all_hidden_states;

    // eplb
    if (expert_balancer_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(eplb_step_forward)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        expert_balancer_->stepForward(*model_, executor_collector);
        executor_collector.eplb_step_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    // target model sample
    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_sample)");
        if (model_input.is_fake_stream) {
            if (cp_enabled) {
                model_input.combo_tokens  = saved_combo_tokens;
                model_input.input_lengths = saved_input_lengths;
            }
            model_input.last_hidden_states = model_output.all_hidden_states;
        } else {
            const auto prefill_logprob_rows = stream_groups.needReturnLogProbs() ?
                                                  collectMtpPrefillLogprobRows(stream_groups,
                                                                               /*positions_per_batch=*/1,
                                                                               model_output.logits.size(0)) :
                                                  std::vector<int64_t>{};
            if (!prefill_logprob_rows.empty()) {
                // captureMtpTargetLogprobs uses an empty row vector as its
                // identity sentinel.  Preserve that fast path only when every
                // model row is content; an actually empty content selection
                // is handled above by skipping capture altogether.
                const bool every_row_is_content =
                    static_cast<int64_t>(prefill_logprob_rows.size()) == model_output.logits.size(0);
                target_logprobs =
                    computeMtpTargetLogprobs(model_output.logits,
                                             maxMtpActiveContentTopLogprobs(stream_groups),
                                             static_cast<int64_t>(vocab_size_),
                                             every_row_is_content ? std::vector<int64_t>{} : prefill_logprob_rows);
            }
            CHECK_AND_RETURN_REF(sampler_input,
                                 batch_stream_processor_->gatherSamplerInput(stream_groups, model_input, model_output));
            holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
            sampler_output = std::move(sampler_->forward(sampler_input));
            if (target_logprobs.defined()) {
                RTP_LLM_CHECK(sampler_output.token_ids.defined() && sampler_output.token_ids.dim() == 2);
                RTP_LLM_CHECK_WITH_INFO(
                    sampler_output.raw_logprobs_logits.defined(),
                    "MTP prefill logprobs require the sampler's pre-processing raw logits snapshot");
                // Sparse content capture owns an immutable [content_rows,V]
                // copy already.  The sampler snapshot is batch-compacted by
                // return_logprobs rather than by content phase, so it is only
                // shape-aligned with the identity/all-content path.
                const bool identity_capture = target_logprobs.captured_dense_row_indices.empty();
                finalizeMtpTargetLogprobs(
                    target_logprobs,
                    sampler_output.token_ids.select(/*dim=*/1, sampler_output.token_ids.size(1) - 1),
                    identity_capture ? sampler_output.raw_logprobs_logits : torch::Tensor());
            }
            // Restore the full combo_tokens / input_lengths before the MTP
            // shift logic — under CP both were mutated to rank-local by the
            // target forward's handleInputs and the shift formula assumes a
            // contiguous full sequence (offset += input_length, last token
            // overwrite at offset+input_length-1).
            if (cp_enabled) {
                model_input.combo_tokens  = saved_combo_tokens;
                model_input.input_lengths = saved_input_lengths;
            }
            if (is_dspark_) {
                // Commit features at the original target positions. DSpark's
                // next anchor is sampled by the next proposal round, so the
                // ordinary MTP one-token prefill shift does not apply here.
                model_input.last_hidden_states = model_output.all_hidden_states;
            } else {
                batch_stream_processor_->updatePrefillPostDraftModelInput(
                    model_input, model_output, sampler_output, buffer_holder_, &stream_groups);
            }
        }
    }

    // draft model prefill
    bool use_target_mtp_hidden_buffer = false;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_forward)");
        PrefillProgressScope::mark(PrefillPhase::PREPARE);
        // DSv4 exposes a special rank-local pre-hc residual buffer. Models
        // without that buffer (GLM5/GenericMoe MTP) use the restored full
        // hidden from model_output.all_hidden_states; after tpSyncModelInputs
        // the draft PyWrappedModel CP path slices it with the same CP planner
        // used for combo_tokens.
        if (cp_enabled) {
            auto target_mtp_hidden       = model_->getMtpTargetHiddenStates(-1);
            use_target_mtp_hidden_buffer = target_mtp_hidden.defined() && target_mtp_hidden.numel() > 0;
            RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || use_target_mtp_hidden_buffer,
                                    "DSpark CP commit requires rank-local target features");
            if (use_target_mtp_hidden_buffer) {
                model_input.last_hidden_states = torch::Tensor();
            }
        }
        tpSyncModelInputs(model_input, parallelism_config_);
        maybePrintModelInput(model_input, "prefill post draft model");
        int64_t     start_time_us           = autil::TimeUtility::currentTimeInMicroSeconds();
        const auto& mtp_cache_cfg           = cache_manager_->getMTPModuleCacheConfig(0);
        model_input.kv_block_stride_bytes   = mtp_cache_cfg.kv_block_stride_bytes;
        model_input.kv_scale_stride_bytes   = mtp_cache_cfg.kv_scale_stride_bytes;
        model_input.kv_cache_layer_to_group = draft_kv_cache_layer_to_group;
        if (!cp_enabled || use_target_mtp_hidden_buffer) {
            // Source = main (just ran prefill; its pre-hc buffer is current).
            maybeOverrideLastHiddenWithMtpBuffer(model_input, *model_, cp_enabled);
        } else {
            RTP_LLM_CHECK_WITH_INFO(model_input.last_hidden_states.defined()
                                        && model_input.last_hidden_states.size(0) == model_input.combo_tokens.size(0),
                                    "CP MTP restored hidden rows must match combo tokens before draft split: "
                                    "hidden_rows=%ld combo_tokens=%ld",
                                    model_input.last_hidden_states.defined() ? model_input.last_hidden_states.size(0) :
                                                                               -1,
                                    model_input.combo_tokens.size(0));
        }
        auto* commit       = is_dspark_ ? sp_prefill_draft_model_.get() : draft_model_.get();
        draft_model_output = std::move(commit->forward(model_input));
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (is_dspark_) {
        const bool published = finishDSparkPrefillCachePublication(model_input, streams);
        cache_publication_guard.disarm();
        if (!published)
            return absl::OkStatus();
    }

    if (!isTpRank0() || warm_up_ || streams.size() == 0 || model_input.is_fake_stream) {
        PrefillProgressScope::mark(PrefillPhase::GPU_WAIT);
        cudaSyncAndCheck();
        PrefillProgressScope::mark(PrefillPhase::GPU_DONE);
        return absl::OkStatus();
    }

    if (!cp_enabled && !is_dspark_) {
        maybeOverrideLastHiddenWithMtpBuffer(draft_model_output, *draft_model_);
    }

    // Ordinary MTP seeds the next draft token; DSpark only commits feature KV.
    if (!is_dspark_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_sample)");
        fast_topk_sampler_output       = fast_topk_sampler_->forward(draft_model_output.logits);
        draft_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
        draft_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
    }

    int64_t tps_execute_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
    if (tps_execute_time_us <= 0) {
        tps_execute_time_us = model_forward_us;
    }
    stream_groups.addContextExecuteTimeUs(tps_execute_time_us);
    stream_groups.addFrontendContextExecuteMetrics(tps_execute_time_us);

    // collect metrics
    if (metrics_reporter_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(collect_metrics)");
        executor_collector.context_batch_size = stream_groups.totalContextBatchSize();
        executor_collector.execute_token_size = stream_groups.modelExecuteTokenSize();
        executor_collector.max_seq_len        = stream_groups.maxSeqLen();

        executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
        executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
        executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;
        executor_collector.model_forward_us += model_forward_us;
        tps_collector.addTokenSize(stream_groups.contextExecuteTokenSize(),
                                   stream_groups.contextExecuteTokenSizeWithCache(),
                                   0,
                                   stream_groups.modelExecuteTokenSize(),
                                   tps_execute_time_us);
        // Prefill step has no decode streams, so tokenCountsByPriority() follows
        // the same context/total accounting as the untagged addTokenSize above.
        tps_collector.addTokenSizeByPriority(stream_groups.tokenCountsByPriority(), tps_execute_time_us);
    }

    // dispatch
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dispatch_output)");
        auto result =
            batch_stream_processor_->dispatchPrefill(stream_groups,
                                                     {std::move(model_output), std::move(sampler_output)},
                                                     {std::move(draft_model_output), std::move(draft_sampler_output)},
                                                     draft_last_hidden_states,
                                                     target_logprobs);
        RTP_LLM_LOG_DEBUG("dispatch done");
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

void MtpExecutor::prepareGrpcMtpDeviceState(const std::list<GenerateStreamPtr>& streams, TensorHolder& host_holder) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare grpc input)");
    const auto pinned_i32    = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    auto       to_cuda_async = [&host_holder](const torch::Tensor& tensor) {
        if (!tensor.defined()) {
            return tensor;
        }
        if (tensor.is_cuda()) {
            return tensor;
        }
        if (tensor.numel() == 0) {
            return torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
        }
        if (!tensor.is_pinned()) {
            RTP_LLM_LOG_WARNING("[mtp-grpc] grpc tensor is not pinned; H2D copy may block");
        }
        host_holder.hold_host(tensor);
        return tensor.to(torch::kCUDA, /*non_blocking=*/true);
    };

    for (auto& stream : streams) {
        auto sp_output_buffer = stream->getSPOutputBuffer();
        if (sp_output_buffer == nullptr) {
            continue;
        }
        auto& tensors_holder = sp_output_buffer->tensors_holder;
        if (tensors_holder.empty()) {
            continue;
        }
        if (tensors_holder.size() != 2) {
            RTP_LLM_LOG_WARNING("[mtp-grpc] skip grpc input: tensors_holder_size=%zu, stream=%ld",
                                tensors_holder.size(),
                                stream->streamId());
            tensors_holder.clear();
            continue;
        }
        if (!sp_output_buffer->tokens.defined() || sp_output_buffer->tokens.dim() != 2
            || sp_output_buffer->tokens.size(0) < 1 || sp_output_buffer->tokens.size(1) < 2) {
            RTP_LLM_LOG_WARNING("[mtp-grpc] skip grpc input: invalid tokens, stream=%ld", stream->streamId());
            tensors_holder.clear();
            continue;
        }

        const auto& propose_probs_t  = tensors_holder[0];
        const auto& propose_hidden_t = tensors_holder[1];
        RTP_LLM_CHECK_WITH_INFO(propose_probs_t.defined() && propose_probs_t.numel() > 0,
                                "[mtp-grpc] propose_probs must be non-empty, stream=%ld",
                                stream->streamId());
        if (propose_step_ > 1) {
            const int64_t hidden_dim   = propose_hidden_t.defined() ? propose_hidden_t.dim() : -1;
            const int64_t hidden_numel = propose_hidden_t.defined() ? propose_hidden_t.numel() : -1;
            const bool    valid_hidden =
                propose_hidden_t.defined() && propose_hidden_t.dim() == 2 && propose_hidden_t.size(0) > 0;
            RTP_LLM_CHECK_WITH_INFO(valid_hidden,
                                    "[mtp-grpc] propose_hidden must be non-empty 2-D for multi-step MTP, stream=%ld "
                                    "dim=%ld numel=%ld",
                                    stream->streamId(),
                                    hidden_dim,
                                    hidden_numel);
        }

        sp_output_buffer->all_probs     = to_cuda_async(propose_probs_t);
        sp_output_buffer->hidden_states = to_cuda_async(propose_hidden_t);

        auto       accept_len_cpu     = torch::ones({1}, pinned_i32);
        auto       accept_tokens_cpu  = torch::zeros({1, static_cast<int64_t>(propose_step_ + 1)}, pinned_i32);
        auto       propose_tokens_cpu = torch::empty({1}, pinned_i32);
        auto       next_seq_len_cpu   = torch::empty({1}, pinned_i32);
        auto*      token_ptr          = sp_output_buffer->tokens.data_ptr<int32_t>();
        const auto seq_length         = stream->seqLength();
        accept_tokens_cpu.data_ptr<int32_t>()[0]  = token_ptr[0];
        propose_tokens_cpu.data_ptr<int32_t>()[0] = token_ptr[1];
        next_seq_len_cpu.data_ptr<int32_t>()[0]   = seq_length;

        auto accept_len_gpu     = to_cuda_async(accept_len_cpu);
        auto accept_tokens_gpu  = to_cuda_async(accept_tokens_cpu);
        auto propose_tokens_gpu = to_cuda_async(propose_tokens_cpu);
        auto next_seq_len_gpu   = to_cuda_async(next_seq_len_cpu);

        stream->setMtpAsyncDeviceState(GenerateStream::MtpAsyncDeviceState{
            .epoch                  = 0,
            .accept_len_gpu         = std::move(accept_len_gpu),
            .accept_tokens_gpu      = std::move(accept_tokens_gpu),
            .next_seq_len_gpu       = std::move(next_seq_len_gpu),
            .propose_tokens_gpu     = std::move(propose_tokens_gpu),
            .last_hidden_states_gpu = sp_output_buffer->hidden_states,
            .draft_all_probs_gpu    = sp_output_buffer->all_probs,
            .last_real_seq_len      = seq_length,
            .next_real_seq_len      = seq_length,
        });

        tensors_holder.clear();
    }

    return;
}

absl::Status MtpExecutor::decodeStep(const std::list<GenerateStreamPtr>& streams,
                                     MtpMetricsCollector&                metrics_collector) {
    if (is_dspark_)
        return decodeDSparkStep(streams, metrics_collector);
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.decode_step(decode_stream_size=%zu)", streams.size());
    const int64_t decode_start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    GptModelOutputs draft_prefill_model_output;

    SamplerOutput                         draft_sampler_output;
    speculative::SpeculativeSamplerOutput speculative_sampler_output;
    MtpTargetLogprobs                     target_logprobs;
    std::shared_ptr<MtpTargetLogprobs>    early_target_logprobs_finalize_state;

    // Placeholders shared across draftModelDecode and the post-rejection update.
    torch::Tensor              draft_token_probs_d_t;
    torch::Tensor              hidden_states_d_t;
    torch::Tensor              draft_token_ids_t;
    torch::Tensor              spec_token_ids_t;
    std::vector<torch::Tensor> draft_probs_list;
    torch::Event               accept_len_ready_event = cuda_graph::makeGraphEvent();
    int64_t                    model_forward_us       = 0;
    auto                       spec_logits_result     = std::make_shared<SpecLogitsVerifyRunner::LaunchResult>();

    // Stream-async events are recorded on the main stream as soon as tensors
    // become valid. rejection_event guards accept_len/tokens D2H; draft_event
    // guards all_probs cloning. They stay null when stream-async is off.
    std::shared_ptr<torch::Event> rejection_event;
    std::shared_ptr<torch::Event> draft_event;
    bool                          prev_bookkeeping_synced_for_spec_logits = false;
    bool                          spec_logits_async_launched              = false;
    bool                          spec_logits_processor_present           = false;

    std::shared_ptr<MtpForwardClaims> forward_claims;
    std::optional<StreamGroups>       forward_groups;
    bool                              overlapped_forward = false;
    if (!adaptive_verification_ && useForwardOverlap() && !streams.empty()) {
        // RPC may publish GPU state before its initial host payload is consumed.
        // Consume that payload once before forward; never inspect host mirrors
        // while bookkeeping owns them, or retain empty steady rows in this list.
        std::list<GenerateStreamPtr> fresh_streams;
        for (const auto& stream : streams) {
            if (!stream->hasPendingAsyncBookkeeping()) {
                const auto sp_output = stream->getSPOutputBuffer();
                if (sp_output && !sp_output->tensors_holder.empty()) {
                    fresh_streams.push_back(stream);
                }
            }
        }
        prepareGrpcMtpDeviceState(fresh_streams, buffer_holder_);
        auto claims = std::make_shared<MtpForwardClaims>();
        for (const auto& stream : streams) {
            if (stream->isFakeStream() || !stream->tryAcquireMtpForwardClaim()) {
                break;
            }
            claims->streams.push_back(stream);
        }
        if (claims->streams.size() == streams.size()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(gather_forward_device_state)");
            // The gather validates every row before enqueueing any CUDA work.
            // submitted also protects an exception during device preparation.
            claims->submitted = true;
            auto prepared     = batch_stream_processor_->tryGatherDecodeForwardInput(
                streams, buffer_holder_, fast_topk_sampler_->compactPointMassEnabled());
            if (prepared) {
                model_input = std::move(*prepared);
                forward_groups.emplace(streams, /*mtp_forward_only=*/true);
                forward_claims     = std::move(claims);
                overlapped_forward = true;
            } else {
                claims->submitted = false;
            }
        }
    }
    if (!overlapped_forward) {
        if (adaptive_verification_ && useStreamAsync()) {
            spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        }
        waitPreviousBookkeepingAndKvSwaps(streams);
        // Host-derived metadata is only gathered after CPU bookkeeping settles.
        forward_groups.emplace(streams);
        prepareGrpcMtpDeviceState(streams, buffer_holder_);
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(gather_model_input)");
        const int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        auto model_input_status     = batch_stream_processor_->gatherDecodeModelInput(*forward_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input = std::move(model_input_status.value());
        executor_collector.gather_model_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    StreamGroups stream_groups = std::move(*forward_groups);

    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_input_rank0)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run  = streams.empty() && !enable_ffn_disaggregate_;
        if (model_input.skip_run) {
            tpSyncModelInputs(model_input, parallelism_config_);
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    metrics_collector.not_skip = true;

    // TODO(yinzhi): consider beam search & lora

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_decode_input_and_tp_sync)");
        if (isTpRank0()) {
            if (!overlapped_forward) {
                if (propose_step_ == 1) {
                    batch_stream_processor_->prepareOneStepSpecDecodeModelInput(
                        stream_groups, model_input, buffer_holder_);
                } else {
                    batch_stream_processor_->prepareDecodeDraftModelInput(stream_groups, model_input, buffer_holder_);
                }
            }
            ensureModelInputsOnCuda(model_input, "decode.prepare_decode_input");
        }
        tpSyncModelInputs(model_input, parallelism_config_);
        if (model_input.skip_run) {
            return absl::OkStatus();
        }
        ensureModelInputsOnCuda(model_input, "decode.after_tp_sync");
    }
    ProfileStepGuard profile_guard(profile_step_start_, profile_step_finish_);
    size_t batch_size             = model_input.input_lengths.size(0);
    spec_logits_processor_present = isTpRank0() && !model_input.is_fake_stream && hasSpecLogitsProcessor(streams);
    if (isTpRank0() && !model_input.is_fake_stream && hasUnsupportedMtpStatefulLogitsProcessor(streams)) {
        return absl::InternalError(
            "MTP spec decode found a stateful logits processor without SpecLogitsProcessor support; "
            "disable MTP or implement spec verify for this processor");
    }

    // release hold buffers before draft model forward
    releaseAllModelBuffers();

    if (shouldSkipFakeStreamForStop(model_input, "target/draft forward")) {
        return absl::OkStatus();
    }

    if (adaptive_session_ && !model_input.is_fake_stream) {
        py::gil_scoped_acquire gil;
        adaptive_session_->attr("begin")(adaptiveRequestIds(stream_groups));
    }
    launchTargetVerifyPrepareAsync(model_input, batch_size);

    if (propose_step_ > 1) {
        if (shouldSkipFakeStreamForStop(model_input, "draftModelDecode")) {
            if (useAsyncPrepare()) {
                target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
            }
            releaseAllModelBuffers();
            return absl::OkStatus();
        }
        model_input.kv_cache_layer_to_group = draft_kv_cache_layer_to_group;
        RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode start");
        draftModelDecode(model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);
        RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode end");
    }
    if (useAsyncPrepare()) {
        // prepareAttentionInputs mutates PyWrappedModel state consumed by forward().
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_target_verify_prepare)");
        target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    }

    auto draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());

    torch::Tensor  adaptive_caps;
    torch::Tensor  adaptive_rows;
    const bool     packed_verify = adaptive_verification_ && !warm_up_ && !model_input.is_fake_stream;
    GptModelInputs dense_verify_input;
    if (packed_verify) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.adaptive_pack");
        if (isTpRank0()) {
            py::gil_scoped_acquire gil;
            auto                   plan = adaptive_session_->attr("plan")().cast<py::tuple>();
            adaptive_caps               = plan[0].cast<torch::Tensor>();
            adaptive_rows               = plan[1].cast<torch::Tensor>();
        } else {
            adaptive_caps = torch::empty({static_cast<int64_t>(batch_size)}, model_input.combo_tokens.options());
        }
        if (parallelism_config_.tp_size > 1) {
            execBroadcast({{adaptive_caps}, 0});
            if (!isTpRank0()) {
                auto rows =
                    torch::arange(batch_size * (propose_step_ + 1), adaptive_caps.options().dtype(torch::kInt64));
                auto keep     = rows.remainder(propose_step_ + 1) <= adaptive_caps.repeat_interleave(propose_step_ + 1);
                adaptive_rows = rows.masked_select(keep);
            }
        }
        dense_verify_input            = model_input;
        model_input.combo_tokens      = model_input.combo_tokens.index_select(0, adaptive_rows);
        model_input.input_lengths     = adaptive_caps + 1;
        model_input.lm_output_indexes = torch::arange(adaptive_rows.numel(), adaptive_caps.options());
        if (model_input.combo_position_ids.defined() && model_input.combo_position_ids.numel() > 0) {
            model_input.combo_position_ids = model_input.combo_position_ids.index_select(0, adaptive_rows);
        }
        if (model_input.combo_tokens_type_ids.defined() && model_input.combo_tokens_type_ids.numel() > 0) {
            model_input.combo_tokens_type_ids = model_input.combo_tokens_type_ids.index_select(0, adaptive_rows);
        }
    }

    {
        if (shouldSkipFakeStreamForStop(model_input, "target verify forward")) {
            releaseAllModelBuffers();
            return absl::OkStatus();
        }
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_output          = runTargetVerifyForward(model_input, stream_groups);
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (packed_verify) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.adaptive_unpack");
        if (isTpRank0()) {
            py::gil_scoped_acquire gil;
            adaptive_session_->attr("target_done")();
        }
        if (!isCpContextRequest(parallelism_config_, model_input)) {
            maybeOverrideLastHiddenWithMtpBuffer(model_output, *model_);
        }
        const auto restore = [&](torch::Tensor& value) {
            if (value.defined() && value.numel() > 0 && value.size(0) == adaptive_rows.numel()) {
                auto shape = value.sizes().vec();
                shape[0]   = batch_size * (propose_step_ + 1);
                auto dense = torch::zeros(shape, value.options());
                dense.index_copy_(0, adaptive_rows, value);
                value = std::move(dense);
            }
        };
        restore(model_output.logits);
        restore(model_output.hidden_states);
        restore(model_output.all_hidden_states);
        restore(model_output.all_logits);
        model_input = std::move(dense_verify_input);
    }

    if (overlapped_forward) {
        // DeepInfer-style ordering: enqueue the next GPU forward first, then
        // finish the previous CPU update before reading history or grammar.
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_bookkeeping_after_forward)");
        waitPreviousBookkeepingAndKvSwaps(streams);
        for (const auto& stream : streams) {
            stream->step();  // normally performed by the host input gather
        }
        stream_groups                           = StreamGroups(streams);
        prev_bookkeeping_synced_for_spec_logits = true;
        spec_logits_processor_present           = hasSpecLogitsProcessor(streams, /*skip_finished=*/true);
    }

    if (isTpRank0() && !model_input.is_fake_stream && stream_groups.needReturnLogProbs()) {
        // Keep the complete dense target layout as an O(1) view for every
        // decode batch, including mixed batches. Acceptance later selects only
        // emitted rows from requesting streams. Compacting here would make a
        // 127/128 mixed batch duplicate nearly the entire [R,V] LM-head output.
        target_logprobs = captureMtpDecodeTargetLogprobs(
            model_output.logits, stream_groups.maxTopLogProbs(), static_cast<int64_t>(vocab_size_));
    }

    // trick: update draft sampler output after spec decode to avoid kernel launch overhead
    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_draft_sampler_output)");
        if (!model_input.is_fake_stream) {
            if (propose_step_ == 1) {
                batch_stream_processor_->updateOneStepDraftSamplerOutput(stream_groups,
                                                                         draft_sampler_output,
                                                                         draft_token_probs_d_t,
                                                                         buffer_holder_,
                                                                         fast_topk_sampler_->compactPointMassEnabled());
            } else {
                batch_stream_processor_->updateMultiStepDraftSamplerOutput(
                    stream_groups,
                    draft_sampler_output,
                    draft_token_ids_t,
                    spec_token_ids_t,
                    draft_token_probs_d_t,
                    draft_probs_list,
                    fast_topk_sampler_->compactPointMassEnabled());
            }
        }
    }

    if (spec_logits_processor_present && propose_step_ > 1 && draft_token_ids_t.defined()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(launch_spec_logits_verify_async)");
        if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
            spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
            stream_groups                           = StreamGroups(streams);
            prev_bookkeeping_synced_for_spec_logits = true;
        }

        auto spec_streams = streams;
        auto draft_tokens = draft_token_ids_t;
        spec_logits_verify_async_runner_.launch([this,
                                                 spec_streams = std::move(spec_streams),
                                                 draft_tokens,
                                                 draft_tokens_ready_event,
                                                 spec_logits_result,
                                                 overlapped_forward]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_async_worker)");
            try {
                *spec_logits_result = buildSpecLogitsVerifyInline(
                    spec_streams, draft_tokens, std::move(draft_tokens_ready_event), overlapped_forward);
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("spec logits async worker failed: %s", e.what());
                throw;
            } catch (...) {
                RTP_LLM_LOG_ERROR("spec logits async worker failed with unknown exception");
                throw;
            }
        });
        spec_logits_async_launched = true;
    }

    if (spec_logits_processor_present && !spec_logits_async_launched) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_inline)");
        if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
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
            streams, draft_sampler_output.token_ids, std::move(draft_tokens_ready_event), overlapped_forward);
    }

    if (spec_logits_async_launched) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_spec_logits_verify_async)");
        spec_logits_verify_async_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
    if (spec_logits_processor_present && !spec_logits_result->has_active_processor
        && spec_logits_result->skipped_ineligible_processors == 0) {
        return absl::InternalError("MTP async spec logits processor is present but no verify artifact was produced; "
                                   "disable MTP/async or implement spec verify for this processor");
    }

    // eplb
    if (expert_balancer_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(eplb_step_forward)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        expert_balancer_->stepForward(*model_, executor_collector);
        executor_collector.eplb_step_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    SamplerOutput sampler_output;
    torch::Tensor post_rejection_selected_tokens;
    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(rejection_sampling)");

        if (model_input.is_fake_stream) {
            auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
            if (mtpFusionEnabled()) {
                // The post-rejection kernel initializes fake acceptance and
                // produces the next-input indices/token in the same launch.
                speculative_sampler_output.accept_len    = torch::empty({1}, options);
                speculative_sampler_output.accept_tokens = torch::empty({1, (int64_t)(propose_step_ + 1)}, options);
            } else {
                speculative_sampler_output.accept_len    = torch::full({1}, (int64_t)(propose_step_ + 1), options);
                speculative_sampler_output.accept_tokens = torch::zeros({1, (int64_t)(propose_step_ + 1)}, options);
            }
        } else {
            // gatherSpecSamplerInput reads host stream state updated by the previous
            // bookkeeping worker. DROP_BROAD_SYNC therefore needs this narrow sync
            // unless the broad sync at decodeStep start already waited.
            if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
                RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                    "executor.mtp.decode_step(wait_prev_bookkeeping_pre_sampler,stream_count=%zu)", streams.size());
                spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
                // Rebuild after waiting so cached maxSeqLen/batch sizes reflect
                // the host stream state that sampler input is about to read.
                stream_groups = StreamGroups(streams);
            }

            // target model sample
            CHECK_AND_RETURN_REF(
                sampler_input,
                batch_stream_processor_->gatherSpecSamplerInput(stream_groups,
                                                                model_input,
                                                                model_output,
                                                                *spec_logits_result,
                                                                sampler_->optimizedSamplingEnabled()
                                                                    && draft_sampler_output.draft_point_mass,
                                                                draft_sampler_output.token_ids,
                                                                /*allow_deferred_sampling=*/true,
                                                                /*allow_inplace_logits=*/glm5_target_ && !target_logprobs.defined()));
            holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
            if (packed_verify) {
                if (sampler_input.spec_mask_ready_event) {
                    sampler_input.spec_mask_ready_event->block(cuda_graph::graphGetCurrentStream());
                }
                sampler_input.spec_cap_gpu = sampler_input.spec_cap_gpu.defined() ?
                                                 torch::minimum(sampler_input.spec_cap_gpu, adaptive_caps) :
                                                 adaptive_caps;
            }
            if (sampler_input.defer_token_sampling && draft_sampler_output.draft_point_mass) {
                // Filtering does not consume RNG. Reserve rejection state after its
                // kernels are submitted, in the same order as batchSample below.
                sampler_input.rejection_rows = propose_step_ + 1;
                sampler_input.rejection_generators.reserve(streams.size());
                for (const auto& stream : streams) {
                    sampler_input.rejection_generators.push_back(stream->getGenerator());
                }
            }
            sampler_output           = std::move(sampler_->forward(sampler_input));
            RTP_LLM_CHECK_WITH_INFO(
                !packed_verify || sampler_output.deferred_token_sampling,
                "adaptive verification requires the logits rejection sampler; disable adaptive verification to use legacy sampling");
            if (!sampler_output.deferred_token_sampling) {
                sampler_output.all_probs = reshapeMtpTargetAllProbs(sampler_output.all_probs,
                                                                static_cast<int64_t>(batch_size),
                                                                static_cast<int64_t>(propose_step_ + 1),
                                                                sampler_output.all_probs.size(-1));
                if (sampler_output.all_probs_indices.defined()) {
                    sampler_output.all_probs_indices =
                        sampler_output.all_probs_indices.reshape_as(sampler_output.all_probs);
                }
            } else {
                sampler_output.verify_logits =
                    sampler_output.verify_logits.reshape({static_cast<int64_t>(batch_size),
                                                          static_cast<int64_t>(propose_step_ + 1),
                                                          sampler_output.verify_logits.size(-1)});
                if (sampler_output.verify_candidate_ids.defined()) {
                    sampler_output.verify_candidate_ids =
                        sampler_output.verify_candidate_ids.reshape_as(sampler_output.verify_logits);
                    sampler_output.verify_dense_fallback =
                        sampler_output.verify_dense_fallback.reshape({static_cast<int64_t>(batch_size),
                                                                      static_cast<int64_t>(propose_step_ + 1),
                                                                      sampler_input.logits.size(1)});
                }
            }

            // rejection sampling
            if (sampler_output.deferred_token_sampling && sampler_input.spec_cap_gpu.defined()) {
                if (sampler_input.spec_mask_ready_event) {
                    sampler_input.spec_mask_ready_event->block(cuda_graph::graphGetCurrentStream());
                }
                recordSpecTensorUseOnCurrentStream(sampler_input.spec_cap_gpu);
            }
            speculative_sampler_output = speculative_sampler_->forward(streams, draft_sampler_output, sampler_output);
            applySpecLogitsAcceptLenCap(
                sampler_input, sampler_output, speculative_sampler_output, batch_size, propose_step_);
            if (packed_verify) {
                std::vector<bool> forced;
                for (const auto& stream : stream_groups.allStreams()) {
                    forced.push_back(stream->forceSpAccept());
                }
                py::gil_scoped_acquire gil;
                adaptive_session_->attr("observe")(speculative_sampler_output.accept_len - 1, forced);
            }
        }

        batch_stream_processor_->updateDecodePostDraftModelInput(
            model_input,
            model_output,
            speculative_sampler_output,
            batch_size,
            hidden_states_d_t,
            buffer_holder_,
            parallelism_config_.tp_size == 1 ? &post_rejection_selected_tokens : nullptr);
        if (metrics_reporter_) {
            accept_len_ready_event.record(cuda_graph::graphGetCurrentStream());
        }
    } else {
        model_input.lm_output_indexes =
            torch::empty({(int64_t)batch_size}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        model_input.last_hidden_states = model_output.all_hidden_states;
    }

    // Record before broadcast/draft work so the worker waits only for
    // accept_len/accept_tokens, not the queue tail.
    if (useStreamAsync()) {
        rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        rejection_event->record(cuda_graph::graphGetCurrentStream());
    }

    if (!packed_verify) {
        maybeOverrideLastHiddenWithMtpBuffer(model_input, *model_);
    }
    broadcastPostRejectionInputs(model_input, stream_groups, post_rejection_selected_tokens);
    // Draft-prefill inputs are finalized only after rejection sampling updates
    // combo_tokens/last_hidden_states/lm_output_indexes and the TP broadcast
    // propagates them. Preparing before this point can leave the CUDA graph
    // attention/KV buffers stale while forward() uses the post-rejection token
    // and hidden tensors.
    model_input.is_draft_extend = true;
    launchDraftPrefillPrepareAsync(model_input);

    {
        if (useAsyncPrepare()) {
            // prepareAttentionInputs mutates PyWrappedModel state consumed by forward().
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_draft_prefill_prepare)");
            draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        }
        if (shouldSkipFakeStreamForStop(model_input, "draft prefill forward")) {
            model_input.is_draft_extend = false;
            releaseAllModelBuffers();
            return absl::OkStatus();
        }

        if (!warm_up_ && shouldFinalizeMtpTargetLogprobsEarly(useStreamAsync(), target_logprobs)) {
            early_target_logprobs_finalize_state = launchEarlyMtpTargetLogprobsFinalize(
                stream_groups, speculative_sampler_output, std::move(target_logprobs), rejection_event);
            RTP_LLM_CHECK(early_target_logprobs_finalize_state != nullptr);

            // Rejection sampling and updateDecodePostDraftModelInput have
            // consumed the target logits. The early payload now owns the view
            // needed by its worker, so drop this second owner before draft
            // forward. Once the worker finishes its recorded-stream use, the
            // allocator can recycle the complete LM-head block for draft work.
            model_output.logits = torch::Tensor();
            RTP_LLM_CHECK(!model_output.logits.defined());
        }

        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        try {
            draft_prefill_model_output  = runDraftPrefillForward(model_input);
            model_input.is_draft_extend = false;
        } catch (...) {
            model_input.is_draft_extend = false;
            auto forward_exception      = std::current_exception();
            try {
                finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("early MTP target-logprob finalize also failed while unwinding draft-prefill "
                                  "forward: %s",
                                  e.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR(
                    "early MTP target-logprob finalize also failed with an unknown exception while unwinding "
                    "draft-prefill forward");
            }
            std::rethrow_exception(forward_exception);
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (!isTpRank0() || warm_up_ || streams.size() == 0 || model_input.is_fake_stream) {
        finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    // draft model sample
    SamplerOutput draft_prefill_sampler_output;
    try {
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_sample)");
            adaptivePredict(stream_groups, 0, draft_prefill_model_output.logits);
            auto fast_topk_sampler_output          = fast_topk_sampler_->forward(draft_prefill_model_output.logits);
            draft_prefill_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
            draft_prefill_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
        }

        // Record after draft_model_sample so worker all_probs/token_ids reads wait
        // on the earliest valid point, not metrics or dispatch slicing.
        if (useStreamAsync()) {
            draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            draft_event->record(cuda_graph::graphGetCurrentStream());
        }
    } catch (...) {
        auto draft_exception = std::current_exception();
        try {
            finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("early MTP target-logprob finalize also failed while unwinding draft sampling: %s",
                              e.what());
        } catch (...) {
            RTP_LLM_LOG_ERROR(
                "early MTP target-logprob finalize also failed with an unknown exception while unwinding draft sampling");
        }
        std::rethrow_exception(draft_exception);
    }

    // The early worker has overlapped both draft-prefill forward and its top-k.
    // Recover the compact payload before the regular bookkeeping worker uses
    // the same single-slot runner.
    finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);

    if (metrics_reporter_ || stream_groups.needFrontendMetricStreaming()) {
        collectDecodeMetrics(stream_groups, accept_len_ready_event, speculative_sampler_output, metrics_collector);
    }

    const int64_t decode_execute_time_us       = autil::TimeUtility::currentTimeInMicroSeconds() - decode_start_time_us;
    metrics_collector.generate_execute_time_us = decode_execute_time_us;
    const int64_t engine_generate_token_num    = metrics_collector.sp_engine_collector.total_accepted_token_num;
    stream_groups.addGenerateExecuteTimeUs(decode_execute_time_us);
    if (engine_generate_token_num > 0) {
        // Keep the private frontend cumulative counters on the exact same
        // one-step-delayed accepted-token/time pair used by rtp_llm_generate_tps.
        stream_groups.addFrontendGenerateExecuteMetrics(decode_execute_time_us, engine_generate_token_num);
    }

    // Select from the actual executed batch after previous async bookkeeping
    // has settled, not the original scheduled list which can contain finished
    // streams. One owner avoids weighting the gauge by batch size.
    if (isKmonMetricReportingEnabled() && metrics_reporter_ && isTpRank0() && !warm_up_) {
        for (const auto& stream : stream_groups.allStreams()) {
            if (!stream->isFakeStream() && stream->generateConfig()->frontend_metric_streaming) {
                auto owner = std::dynamic_pointer_cast<NormalGenerateStream>(stream);
                if (owner) {
                    metrics_collector.frontend_tpot_sample = owner->beginFrontendSpTpotSample();
                    break;
                }
            }
        }
    }

    return dispatchDecodeOutput(stream_groups,
                                streams,
                                speculative_sampler_output,
                                std::move(target_logprobs),
                                std::move(draft_prefill_model_output),
                                std::move(draft_prefill_sampler_output),
                                std::move(rejection_event),
                                std::move(draft_event),
                                std::move(forward_claims));
}

void MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& model_input, size_t batch_size) {
    if (!useAsyncPrepare() || adaptive_verification_) {
        return;
    }
    if (isCpContextRequest(parallelism_config_, model_input)) {
        // REBASE CONFLICT CONTEXT(async-prepare-cp): PyWrappedModel::forward
        // rewrites CP context inputs via ContextParallelProcessor::handleInputs
        // before inline prepare. Async prepare runs before forward and would
        // fill CudaGraph attention buffers from pre-CP metadata.
        RTP_LLM_LOG_DEBUG("[MTP decode] skip target-verify async prepare for CP context request");
        return;
    }
    const auto& cache_cfg = cache_manager_->cacheConfig();
    // NOTE: combo_tokens never used in prepare stage, so it is safe to use shallow copy
    auto model_input_copy                    = model_input;
    model_input_copy.kv_block_stride_bytes   = cache_cfg.kv_block_stride_bytes;
    model_input_copy.kv_scale_stride_bytes   = cache_cfg.kv_scale_stride_bytes;
    model_input_copy.kv_cache_layer_to_group = target_kv_cache_layer_to_group;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        // Async prepare only needs the token count for metadata/cudagraph sizing.
        // The actual target-verify token ids are produced by draftModelDecode below.
        model_input_copy.combo_tokens =
            torch::empty({static_cast<int64_t>(batch_size * (propose_step_ + 1))}, cuda_i32);
#if USING_CUDA
        // Multi-step MTP carries two adjacent positions into this point:
        // sequence_lengths is the draft decode position, while prefix_lengths
        // is the number of target KV rows that are actually initialized. Target
        // verification must start at the latter or it skips the carried target
        // token and reads an unwritten/stale KV row on the next attention call.
        torch::Tensor target_prefix_lengths_for_prepare = model_input.prefix_lengths;
        if ((!target_prefix_lengths_for_prepare.defined()
             || target_prefix_lengths_for_prepare.numel() < static_cast<int64_t>(batch_size))
            && model_input.sequence_lengths.defined()) {
            target_prefix_lengths_for_prepare = model_input.sequence_lengths - 1;
        }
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
    model_input_copy.sequence_lengths =
        torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    model_input_copy.is_target_verify = true;
    if (isCpContextRequest(parallelism_config_, model_input_copy)) {
        // The function entry receives draft-decode-shaped inputs; only after
        // this rewrite is the eventual target-verify CP context visible.
        RTP_LLM_LOG_DEBUG("[MTP decode] skip target-verify async prepare after CP target rewrite");
        return;
    }
    ensureModelInputsOnCuda(model_input_copy, "decode.target_prepare");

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

void MtpExecutor::launchDraftPrefillPrepareAsync(const GptModelInputs& model_input) {
    if (!useAsyncPrepare()) {
        return;
    }
    if (mtp_indexer_share_enabled_) {
        // The accepted-row lm_output_indexes are produced after this overlap
        // point. Inline prepare in forward must copy those final row ids into
        // the draft-extend graph; preparing here would capture stale rows.
        return;
    }
    if (shouldSkipFakeStreamForStop(model_input, "draft prefill async prepare")) {
        return;
    }
    if (isCpContextRequest(parallelism_config_, model_input)) {
        // REBASE CONFLICT CONTEXT(async-prepare-cp): draft prefill uses the
        // same CP input rewrite in PyWrappedModel::forward as target verify.
        // Let forward build attention inputs after that rewrite.
        RTP_LLM_LOG_DEBUG("[MTP decode] skip draft-prefill async prepare for CP context request");
        return;
    }
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // AsyncRunner value-captures model_input on its own stream/thread, so later
    // main-stream mutations cannot affect draft prefill prepare.
    auto* prefill_model    = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    auto  model_input_copy = model_input;
    model_input_copy.kv_block_stride_bytes   = mtp_cache_cfg.kv_block_stride_bytes;
    model_input_copy.kv_scale_stride_bytes   = mtp_cache_cfg.kv_scale_stride_bytes;
    model_input_copy.kv_cache_layer_to_group = draft_kv_cache_layer_to_group;
    ensureModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare");
    auto input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    input_ready_event->record(cuda_graph::graphGetCurrentStream());
    draft_prefill_prepare_runner_.launch(
        [this, prefill_model, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_draft_prefill_input)");
            input_ready_event->block(cuda_graph::graphGetCurrentStream());
            if (shouldSkipFakeStreamForStop(model_input_copy, "draft prefill async prepare")) {
                return;
            }
            checkModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare.forwarded");
            prefill_model->prepareAttentionInputs(model_input_copy);
        });
}

// REBASE CONFLICT CONTEXT(518707c73): source branch introduced this helper to
// replace broad cudaStreamSynchronize with targeted bookkeeping stream/event
// ordering. Keep it after the new base async prepare helpers.
void MtpExecutor::waitPreviousBookkeepingAndKvSwaps(const std::list<GenerateStreamPtr>& streams) {
    // Cap outstanding stream-async bookkeeping to one step unless DROP_BROAD_SYNC
    // is on. Device state handles host staleness; swap events handle linear KV.
    if (useStreamAsync() && !useDropBroadSync()) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.decode_step(wait_prev_bookkeeping,stream_count=%zu)",
                                      streams.size());
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    } else if (useStreamAsync()) {
        // DROP_BROAD_SYNC: skip CPU wait but still ensure GPU stream ordering.
        // The bookkeeping runner may have launched GPU kernels (D2H staging,
        // block table updates) on its own stream; the compute stream must wait
        // for those before reading the same buffers in forward().
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stream_wait_prev_bookkeeping)");
        spec_bookkeeping_runner_.streamWait(cuda_graph::graphGetCurrentStream());
    }

    // Linear attention may rewrite KV mappings via swapLinearBlocks; wait on
    // producer events before target verify reads KV, even when broad sync is off.
    {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.decode_step(wait_pending_linear_attn_swaps,stream_count=%zu)",
                                      streams.size());
        for (auto& stream : streams) {
            auto event_handle = stream->getPendingSwapDoneEvent();
            if (event_handle) {
                auto event = std::static_pointer_cast<torch::Event>(event_handle);
                event->block(cuda_graph::graphGetCurrentStream());
                stream->clearPendingSwapDoneEvent();
            }
        }
    }
}

GptModelOutputs MtpExecutor::runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_model_verify)");
    maybePrintModelInput(model_input, "decode target model");
    model_input.is_target_verify        = true;
    model_input.kv_cache_layer_to_group = target_kv_cache_layer_to_group;
    RTP_LLM_LOG_DEBUG(
        "[MTP decode] target model verify forward start, input_lengths_size=%ld, prefix_lengths_size=%ld, seq_lengths_size=%ld",
        model_input.input_lengths.size(0),
        model_input.prefix_lengths.size(0),
        model_input.sequence_lengths.size(0));

    // Linear-attention only: page table advances every token. Standard paged
    // attention (MHA/MLA) page table rarely changes within a propose+verify
    // cycle, so the re-gather is skipped there.
    if (is_linear_attention_model_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_kv_cache_kernel_block_id)");
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());

        if (tp_rank_ == 0) {
            model_input.kv_cache_kernel_block_id =
                batch_stream_processor_->gatherKvCacheKernelBlockId(stream_groups, buffer_holder_).value();
        }

        if (parallelism_config_.tp_size > 1) {
            execBroadcast({{model_input.kv_cache_kernel_block_id}, 0});
        }

        // Focused refresh of device block tables and graph-held buffers,
        // skipping unrelated prepareAttentionInputs work.
        model_->updateKVCacheKernelBlockId(model_input);

        // Optional pre-kernel safety check. It performs D2H and can hide the
        // async race being diagnosed, so keep it out of the default hot path.
        if (debugTargetVerifyInputEnabled()) {
            debugCheckLinearBlockMapAtKernelRead(model_input, stream_groups);
        }
    }

    ensureModelInputsOnCuda(model_input, "decode.target_verify_forward");
    logMtpDecodeModelInput("target_verify_forward_input", model_input);
    GptModelOutputs model_output = model_->forward(model_input);
    logMtpDecodeModelOutput("target_verify_forward_output", model_output, model_input.is_fake_stream);
    RTP_LLM_LOG_DEBUG("[MTP decode] target model verify forward end");
    model_input.is_target_verify = false;
    return model_output;
}

SpecLogitsVerifyRunner::LaunchResult
MtpExecutor::buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                         const torch::Tensor&                draft_tokens,
                                         std::shared_ptr<torch::Event>       draft_tokens_ready_event,
                                         bool                                skip_finished_streams) {
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams            = streams.size();
    task.propose_step             = static_cast<int>(propose_step_);
    task.vocab_size               = vocab_size_;
    task.draft_tokens             = draft_tokens;
    task.draft_tokens_ready_event = std::move(draft_tokens_ready_event);

    size_t stream_idx = 0;
    for (const auto& stream : streams) {
        // An overlapped forward may contain a row finished by the previous CPU
        // update. Keep its batch slot for EP, but never advance its grammar.
        if (skip_finished_streams && isMtpRowDone(stream)) {
            ++stream_idx;
            continue;
        }
        size_t processor_idx = 0;
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            auto spec_processor = std::dynamic_pointer_cast<SpecLogitsProcessor>(processor);
            if (spec_processor) {
                task.active.push_back({spec_processor,
                                       stream_idx,
                                       processor_idx,
                                       static_cast<uint64_t>(stream->streamId()),
                                       static_cast<int64_t>(stream->seqLength()),
                                       static_cast<int64_t>(stream->outputTokenLen())});
            }
            ++processor_idx;
        }
        ++stream_idx;
    }

    if (task.active.empty()) {
        return {};
    }
    return spec_logits_verify_runner_->buildInline(task);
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

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs&      model_input,
                                               const StreamGroups&  stream_groups,
                                               const torch::Tensor& selected_tokens) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_post_rejection)");
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // Broadcast only fields updated after rejection sampling. They are all
    // device-resident, so this stays NCCL-only and rank 0's rejection-sampled
    // view replaces non-root local target-verify outputs.
    if (parallelism_config_.tp_size > 1) {
        execBroadcast({{model_input.combo_tokens}, 0});
        execBroadcast({{model_input.last_hidden_states}, 0});
        execBroadcast({{model_input.lm_output_indexes}, 0});
    }
    if (model_input.combo_tokens.defined() && model_input.lm_output_indexes.defined()) {
        const auto all_streams = stream_groups.allStreams();
        if (!all_streams.empty()) {
            auto target_token_gpu = selected_tokens;
            if (!target_token_gpu.defined()) {
#if USING_CUDA
                if (mtpFusionEnabled() && model_input.combo_tokens.is_cuda()
                    && model_input.combo_tokens.scalar_type() == torch::kInt32
                    && model_input.lm_output_indexes.scalar_type() == torch::kInt32) {
                    target_token_gpu =
                        torch::empty({model_input.lm_output_indexes.numel()}, model_input.combo_tokens.options());
                    invokeMtpSelectedTokens(model_input.combo_tokens,
                                            model_input.lm_output_indexes,
                                            target_token_gpu,
                                            cuda_graph::graphGetCurrentStream().stream());
                } else
#endif
                {
                    target_token_gpu =
                        model_input.combo_tokens.index_select(0, model_input.lm_output_indexes.to(torch::kLong))
                            .to(torch::kInt32);
                }
            }
            int64_t batch_idx = 0;
            for (const auto& stream : all_streams) {
                auto sp_output_buffer = stream->getSPOutputBuffer();
                if (sp_output_buffer) {
                    sp_output_buffer->target_token_gpu = target_token_gpu.narrow(0, batch_idx, 1);
                }
                ++batch_idx;
            }
        }
    }
    model_input.kv_block_stride_bytes   = mtp_cache_cfg.kv_block_stride_bytes;
    model_input.kv_scale_stride_bytes   = mtp_cache_cfg.kv_scale_stride_bytes;
    model_input.kv_cache_layer_to_group = draft_kv_cache_layer_to_group;
}

GptModelOutputs MtpExecutor::runDraftPrefillForward(GptModelInputs& model_input) {
    // FIX: always use sp_prefill_draft_model_ when it exists (Method B), so
    // every DP rank dispatches mega_moe on the SAME cloned _mega_buf B every
    // step. The previous gate `!model_input.is_fake_stream` sent fake-stream
    // ranks down draft_model_ (original _mega_buf A) while real-stream peers
    // went down sp_prefill_draft_model_ (cloned _mega_buf B), and the
    // peer-symmetric NVLink barrier in
    // deep_gemm/include/deep_gemm/comm/barrier.cuh trapped after timeout
    // because each rank's counter advanced on a buffer the other rank never
    // touched.
    //
    // Fake decode streams are constructed with propose_step+1 tokens — the
    // same shape as a real target-verify output — so the captured CUDA graph
    // for seq_len=propose_step+1 replays correctly for both fake and real
    // inputs. No per-step cross-rank synchronization is required: each
    // mega_moe call is itself a NVLink collective on buf B and provides its
    // own intra-kernel barrier between peers.
    //
    // See glm5_pd_sep_mtp_nvlink_barrier_crash_debug.md §12 for the
    // empirical trace and earlier Method 6.1 (DP AllReduce) attempt.
    const bool use_sp_prefill_cuda_graph = sp_prefill_draft_model_ != nullptr;
    const bool any_fake_in_dp            = model_input.is_fake_stream;  // diagnostic only
    RTP_LLM_PROFILE_SCOPE_DYNAMIC(
        "executor.mtp.decode_step(draft_model_forward,use_sp=%d,sp_cg=%d,sp_prefill_cg=%d,is_fake=%d,any_fake_dp=%d)",
        static_cast<int>(use_sp_prefill_cuda_graph),
        static_cast<int>(sp_prefill_draft_model_ ? sp_prefill_draft_model_->cudaGraphEnabled() : false),
        static_cast<int>(sp_prefill_draft_model_ ? sp_prefill_draft_model_->prefillCudaGraphMode() : false),
        static_cast<int>(model_input.is_fake_stream),
        static_cast<int>(any_fake_in_dp));
    maybePrintModelInput(model_input, "decode post draft model");
    ensureModelInputsOnCuda(model_input, "decode.draft_prefill_forward");
    logMtpDecodeModelInput("draft_prefill_forward_input", model_input);
    const bool cp_context_request = isCpContextRequest(parallelism_config_, model_input);
    // Use sp_prefill_draft_model_ if CUDA graph is enabled, otherwise use draft_model_.
    GptModelOutputs         draft_prefill_model_output;
    static std::atomic<int> draft_prefill_choice_log_budget{16};
    if (draft_prefill_choice_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
        RTP_LLM_LOG_INFO(
            "[MTP decode] draft prefill model choice use_sp_prefill=%d sp_exists=%d sp_cg=%d "
            "sp_prefill_cg=%d is_fake_stream=%d any_fake_in_dp=%d",
            static_cast<int>(use_sp_prefill_cuda_graph),
            static_cast<int>(sp_prefill_draft_model_ != nullptr),
            static_cast<int>(sp_prefill_draft_model_ ? sp_prefill_draft_model_->cudaGraphEnabled() : false),
            static_cast<int>(sp_prefill_draft_model_ ? sp_prefill_draft_model_->prefillCudaGraphMode() : false),
            static_cast<int>(model_input.is_fake_stream),
            static_cast<int>(any_fake_in_dp));
    }
    if (use_sp_prefill_cuda_graph) {
        draft_prefill_model_output = sp_prefill_draft_model_->forward(model_input);
        if (!cp_context_request) {
            maybeOverrideLastHiddenWithMtpBuffer(draft_prefill_model_output, *sp_prefill_draft_model_);
        }
        if (debugCompareSpPrefillEnabled()) {
            auto clone_if_defined = [](const torch::Tensor& t) { return t.defined() ? t.clone() : torch::Tensor(); };
            auto graph_logits_snapshot     = clone_if_defined(draft_prefill_model_output.logits);
            auto graph_hidden_snapshot     = clone_if_defined(draft_prefill_model_output.hidden_states);
            auto graph_all_hidden_snapshot = clone_if_defined(draft_prefill_model_output.all_hidden_states);
            auto graph_kv_snapshot         = debugMtpPrefillDataEnabled() ?
                                                 tryGetMtpDebugKvCache(sp_prefill_draft_model_.get(), 0, 8) :
                                                 torch::Tensor();
            RTP_LLM_LOG_INFO(
                "[debug-sp-prefill] input combo=%s input_lengths=%s prefix_lengths=%s lm_output_indexes=%s "
                "last_hidden=%s kv_kernel=%s kv_block=%s",
                debugTensorSummary(model_input.combo_tokens).c_str(),
                debugTensorSummary(model_input.input_lengths).c_str(),
                debugTensorSummary(model_input.prefix_lengths).c_str(),
                debugTensorSummary(model_input.lm_output_indexes).c_str(),
                debugTensorSummary(model_input.last_hidden_states).c_str(),
                debugTensorSummary(model_input.kv_cache_kernel_block_id).c_str(),
                debugTensorSummary(model_input.kv_cache_block_id).c_str());
            auto eager_output = draft_model_->forward(model_input);
            if (!cp_context_request) {
                maybeOverrideLastHiddenWithMtpBuffer(eager_output, *draft_model_);
            }
            auto eager_kv_snapshot =
                debugMtpPrefillDataEnabled() ? tryGetMtpDebugKvCache(draft_model_.get(), 0, 8) : torch::Tensor();
            logMtpPrefillStageDiffs(sp_prefill_draft_model_.get(),
                                    draft_model_.get(),
                                    model_input.combo_tokens.defined() ? model_input.combo_tokens.size(0) : -1);
            if (debugMtpPrefillDataEnabled()) {
                RTP_LLM_LOG_INFO("[debug-mtp-prefill-data] layer0_kv_cache graph=%s eager=%s diff=%s",
                                 debugTensorSummary(graph_kv_snapshot, 0).c_str(),
                                 debugTensorSummary(eager_kv_snapshot, 0).c_str(),
                                 debugTensorDiffSummary(graph_kv_snapshot, eager_kv_snapshot).c_str());
            }
            RTP_LLM_LOG_INFO("[debug-sp-prefill] graph logits=%s topk=%s",
                             debugTensorSummary(draft_prefill_model_output.logits).c_str(),
                             debugLogitsTopKSummary(draft_prefill_model_output.logits).c_str());
            RTP_LLM_LOG_INFO("[debug-sp-prefill] eager logits=%s topk=%s",
                             debugTensorSummary(eager_output.logits).c_str(),
                             debugLogitsTopKSummary(eager_output.logits).c_str());
            RTP_LLM_LOG_INFO("[debug-sp-prefill] logits_diff=%s hidden_diff=%s all_hidden_diff=%s",
                             debugTensorDiffSummary(graph_logits_snapshot, eager_output.logits).c_str(),
                             debugTensorDiffSummary(graph_hidden_snapshot, eager_output.hidden_states).c_str(),
                             debugTensorDiffSummary(graph_all_hidden_snapshot, eager_output.all_hidden_states).c_str());
            RTP_LLM_LOG_INFO(
                "[debug-sp-prefill] graph_output_mutation logits=%s hidden=%s all_hidden=%s",
                debugTensorDiffSummary(draft_prefill_model_output.logits, graph_logits_snapshot).c_str(),
                debugTensorDiffSummary(draft_prefill_model_output.hidden_states, graph_hidden_snapshot).c_str(),
                debugTensorDiffSummary(draft_prefill_model_output.all_hidden_states, graph_all_hidden_snapshot)
                    .c_str());
        }
    } else {
        draft_prefill_model_output = draft_model_->forward(model_input);
        if (!cp_context_request) {
            maybeOverrideLastHiddenWithMtpBuffer(draft_prefill_model_output, *draft_model_);
        }
    }
    if (mtp_indexer_share_enabled_) {
        const int64_t batch_size  = model_input.input_lengths.size(0);
        ModelBase*    seed_source = use_sp_prefill_cuda_graph ? sp_prefill_draft_model_.get() : draft_model_.get();
        draft_prefill_model_output.mtp_indexer_topk = seed_source->snapshotMtpIndexerTopk(batch_size).clone();
    }
    logMtpDecodeModelOutput("draft_prefill_forward_output", draft_prefill_model_output, model_input.is_fake_stream);
    return draft_prefill_model_output;
}

void MtpExecutor::collectDecodeMetrics(const StreamGroups&                          stream_groups,
                                       torch::Event&                                accept_len_ready_event,
                                       const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                       MtpMetricsCollector&                         metrics_collector) {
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
                          std::move(accept_len_row_priorities),
                          speculative_sampler_output.accept_metric_rows,
                          speculative_sampler_output.accept_metric_total);
    const int64_t total_accept_len         = accept_len_metrics.total_accept_len;
    executor_collector.generate_batch_size = stream_groups.totalModelBatchSize();
    executor_collector.execute_token_size += total_accept_len;
    executor_collector.max_seq_len = stream_groups.maxSeqLen();

    executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
    executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
    executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;

    sp_engine_collector.total_accepted_token_num     = total_accept_len;
    sp_engine_collector.total_stream_num             = accept_len_metrics.total_stream_num;
    sp_engine_collector.total_propose_token_num      = accept_len_metrics.total_propose_token_num;
    sp_engine_collector.total_verify_draft_token_num = accept_len_metrics.total_verify_draft_token_num;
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
                                               MtpTargetLogprobs                            target_logprobs,
                                               GptModelOutputs                              draft_prefill_model_output,
                                               SamplerOutput                     draft_prefill_sampler_output,
                                               std::shared_ptr<torch::Event>     rejection_event,
                                               std::shared_ptr<torch::Event>     draft_event,
                                               std::shared_ptr<MtpForwardClaims> forward_claims) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output)");
    absl::Status result;
    if (useStreamAsync()) {
        // Hand off to a worker that waits on main-stream rejection/draft events
        // via cudaStreamWaitEvent; the main thread returns immediately.
        result = dispatchDecodeAsync(stream_groups,
                                     speculative_sampler_output,
                                     std::move(target_logprobs),
                                     {std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output)},
                                     std::move(rejection_event),
                                     std::move(draft_event),
                                     std::move(forward_claims));
    } else {
        MergedOutput draft_prefill_output{std::move(draft_prefill_model_output),
                                          std::move(draft_prefill_sampler_output)};
        result = batch_stream_processor_->dispatchDecode(
            stream_groups, speculative_sampler_output, draft_prefill_output, std::move(target_logprobs));
        if (result.ok()) {
            publishSyncMtpDeviceState(stream_groups, speculative_sampler_output, draft_prefill_output);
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
    draft_model_->releaseBuffers();
    if (seed_decode_draft_model_) {
        seed_decode_draft_model_->releaseBuffers();
    }
    if (sp_prefill_draft_model_ && sp_prefill_draft_model_.get() != draft_model_.get()) {
        sp_prefill_draft_model_->releaseBuffers();
    }
}

void MtpExecutor::prepareStreams(const std::list<GenerateStreamPtr>& streams,
                                 std::list<GenerateStreamPtr>&       prefill_streams,
                                 std::list<GenerateStreamPtr>&       decode_streams) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.prepare_streams(stream_size=%zu)", streams.size());

    for (auto& stream : streams) {
        if (is_dspark_) {
            RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                    "DSpark requires one sampling row per request");
            if (stream->isContextStream()) {
                prefill_streams.push_back(stream);
            } else {
                stream->setScoreLen(propose_step_ + 1);
                decode_streams.push_back(stream);
            }
            stream->setReturnAllProbs(true);
            // Host mirrors may be replaced by an in-flight bookkeeping task.
            // A published device state means initialization already happened.
            if (!stream->hasPendingAsyncBookkeeping()) {
                if (!stream->getSPOutputBuffer()) {
                    auto output          = std::make_shared<SpeculativeExecutorStreamOutput>();
                    output->tokens       = torch::zeros({1, 1}, torch::kInt32);
                    output->propose_step = propose_step_;
                    stream->setSPOutputBuffer(std::move(output));
                }
            }
            continue;
        }
        if (useForwardOverlap() && !stream->isContextStream() && !stream->isFakeStream()
            && stream->getMtpAsyncDeviceState().epoch != 0 && stream->scoreLen() == propose_step_ + 1
            && stream->getReturnAllProbs()) {
            // PD transfer can publish device state before the first decode.
            // Skip only after request-level initialization, without inspecting
            // SP mirrors while specUpdate can be replacing them.
            decode_streams.push_back(stream);
            continue;
        }
        torch::Tensor init_seed, init_target, init_propose;
        int64_t       init_sequence_length = 0;
        // split streams into prefill and decode
        if (stream->isContextStream()) {
            prefill_streams.push_back(stream);
        } else {
            stream->setScoreLen(propose_step_ + 1);
            if (stream->getSPOutputBuffer() == nullptr && stream->isPerfTest()) {
                auto sp_output_buffer =
                    makeFakeSPOutputBuffer(data_type_, hidden_size_, draft_vocab_size_, propose_step_);
                stream->setSPOutputBuffer(sp_output_buffer);
            }
            decode_streams.push_back(stream);

            if (mtp_indexer_share_enabled_ && stream->isFakeStream()) {
                const auto& current_state = stream->getMtpAsyncDeviceState();
                if (!current_state.mtp_indexer_topk_gpu.defined()
                    || current_state.mtp_indexer_topk_gpu.numel() != mtp_indexer_topk_) {
                    auto          state       = current_state;
                    auto          options     = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
                    auto          seed        = mtpFusionEnabled() ? torch::empty({1, mtp_indexer_topk_}, options) :
                                                                     torch::full({1, mtp_indexer_topk_}, -1, options);
                    const int64_t seq_len     = std::max<int64_t>(stream->seqLength(), 0);
                    const int64_t valid_count = std::min<int64_t>(seq_len, mtp_indexer_topk_);
                    if (mtpFusionEnabled()) {
                        init_seed            = seed;
                        init_sequence_length = seq_len;
                    } else if (valid_count > 0) {
                        seed.narrow(/*dim=*/1, /*start=*/0, valid_count)
                            .copy_(torch::arange(seq_len - valid_count,
                                                 seq_len,
                                                 torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))
                                       .reshape({1, valid_count}));
                    }
                    state.mtp_indexer_topk_gpu = std::move(seed);
                    stream->setMtpAsyncDeviceState(std::move(state));
                }
            }
        }

        // init sp output buffer if not exist
        stream->setReturnAllProbs(true);
        if (stream->getSPOutputBuffer() == nullptr) {
            const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
            auto       sp_output_buffer = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_output_buffer->tokens    = torch::zeros({1, 2}, torch::kInt32);
            // Pre-allocate device mirrors so ensureSpOutputTokenGpuMirrors() is a
            // no-op in steady-state (no pageable H2D + sync per stream per step).
            if (mtpFusionEnabled()) {
                sp_output_buffer->target_token_gpu   = torch::empty({1}, cuda_i32);
                sp_output_buffer->propose_tokens_gpu = torch::empty({1}, cuda_i32);
                init_target                          = sp_output_buffer->target_token_gpu;
                init_propose                         = sp_output_buffer->propose_tokens_gpu;
            } else {
                sp_output_buffer->target_token_gpu   = torch::zeros({1}, cuda_i32);
                sp_output_buffer->propose_tokens_gpu = torch::zeros({1}, cuda_i32);
            }

            stream->setSPOutputBuffer(sp_output_buffer);
        }

        // set propose_step
        auto sp_output_buffer          = stream->getSPOutputBuffer();
        sp_output_buffer->propose_step = propose_step_;
#if USING_CUDA
        if (init_seed.defined() || init_target.defined() || init_propose.defined()) {
            invokeMtpStreamInit(init_seed,
                                init_target,
                                init_propose,
                                init_sequence_length,
                                cuda_graph::graphGetCurrentStream().stream());
        }
#endif
        ensureSpOutputTokenGpuMirrors(sp_output_buffer);
    }
}

absl::Status MtpExecutor::process(const std::list<GenerateStreamPtr>& streams, int64_t schedule_time_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.process(stream_size=%zu,mtp_step=%zu)", streams.size(), propose_step_);
    const int64_t process_start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    if (schedule_time_us <= 0) {
        schedule_time_us = process_start_time_us;
    }
    const bool          report_metrics = isKmonMetricReportingEnabled();
    MtpMetricsCollector metrics_collector;
    const bool          has_real_stream =
        std::any_of(streams.begin(), streams.end(), [](const auto& stream) { return !stream->isFakeStream(); });
    auto tps_active_guard      = tps_reporter_.makeActiveGuard(report_metrics && metrics_reporter_ && isTpRank0()
                                                          && !warm_up_ && has_real_stream);
    auto wall_tps_active_guard = wall_tps_reporter_.makeActiveGuard(report_metrics && metrics_reporter_ && isTpRank0()
                                                                    && !warm_up_ && has_real_stream);

    std::list<GenerateStreamPtr> prefill_streams;
    std::list<GenerateStreamPtr> decode_streams;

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

    auto& frontend_tpot_sample = metrics_collector.frontend_tpot_sample;
    if (frontend_tpot_sample && metrics_collector.not_skip) {
        const auto& sp = metrics_collector.sp_engine_collector;
        if (sp.total_propose_token_num > 0 && sp.total_stream_num > 0) {
            frontend_tpot_sample->complete(sp.estimateTpotUs());
        }
    }
    // Release pending RPC consumers also on an unreported step.
    frontend_tpot_sample.reset();

    // report metrics
    if (report_metrics && isTpRank0() && metrics_reporter_ && metrics_collector.not_skip) {
        // decode metrics
        auto& tps_collector       = metrics_collector.tps_collector;
        auto& sp_engine_collector = metrics_collector.sp_engine_collector;
        if (sp_engine_collector.total_accepted_token_num) {
            tps_collector.addTokenSize(0,
                                       0,
                                       sp_engine_collector.total_accepted_token_num,
                                       sp_engine_collector.total_accepted_token_num,
                                       metrics_collector.generate_execute_time_us);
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
            tps_collector.addTokenSizeByPriority(accepted_counts_by_priority,
                                                 metrics_collector.generate_execute_time_us);
        }

        RTP_LLM_PROFILE_SCOPE("executor.mtp.process(report_metrics)");
        metrics_reporter_->report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(
            nullptr, &metrics_collector.executor_collector);
        tps_reporter_.report(&metrics_collector.tps_collector);
        wall_tps_reporter_.report(&metrics_collector.tps_collector);
        metrics_reporter_->report<RtpLLMSpeculativeEngineMetrics, RtpLLMSpeculativeEngineMetricsCollector>(
            nullptr, &metrics_collector.sp_engine_collector);
    }

    return absl::OkStatus();
}

bool MtpExecutor::updateEplbConfig(const EPLBConfig& config) {
    if (expert_balancer_) {
        return expert_balancer_->updateEplbConfig(config);
    }
    return true;
}

void MtpExecutor::draftModelDecode(GptModelInputs&             model_input,
                                   const StreamGroups&         stream_groups,
                                   std::vector<torch::Tensor>& draft_probs_list,
                                   torch::Tensor&              draft_token_ids_t,
                                   int64_t&                    model_forward_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(batch_size=%zu)", model_input.combo_tokens.size(0));
    if (shouldSkipFakeStreamForStop(model_input, "draft decode loop")) {
        return;
    }

    const auto& mtp_cache_cfg         = cache_manager_->getMTPModuleCacheConfig(0);
    model_input.kv_block_stride_bytes = mtp_cache_cfg.kv_block_stride_bytes;
    model_input.kv_scale_stride_bytes = mtp_cache_cfg.kv_scale_stride_bytes;

    GptModelOutputs            draft_decode_model_output;
    std::vector<torch::Tensor> draft_token_columns;
    torch::Tensor              spec_prefix_lengths;

    // update TP > 0 batch_size
    size_t batch_size = model_input.combo_tokens.size(0);
    logMtpDecodeModelInput("draft_decode_begin", model_input);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       to_cuda_i32_flat = [this, batch_size](const torch::Tensor& tensor) -> torch::Tensor {
        auto tensor_d = toCudaInt32WithHostHold(tensor, buffer_holder_);
        tensor_d      = tensor_d.reshape({static_cast<int64_t>(batch_size)});
        return tensor_d.is_contiguous() ? tensor_d : tensor_d.contiguous();
    };
    spec_prefix_lengths =
        model_input.prefix_lengths.defined() && model_input.prefix_lengths.numel() > 0 ?
            toCudaInt32WithHostHold(model_input.prefix_lengths, buffer_holder_) :
            (model_input.sequence_lengths.defined() ?
                 (toCudaInt32WithHostHold(model_input.sequence_lengths, buffer_holder_) - 1).to(torch::kInt32) :
                 torch::Tensor());
    // prefix_lengths belongs to the eventual target verify input. Do not expose
    // it to the draft decode forward, whose attention metadata is driven by
    // sequence_lengths. It is restored below when the target input is built.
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
                ordered_seed = mtpFusionEnabled() && seed_rows.size() == 1 ? seed_rows.front() :
                                                                             torch::cat(seed_rows, 0).contiguous();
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

    torch::Tensor pre_target_token_t;
    // Read main-thread-published GPU state, including during overlapped forward.
    // Batch gather: pre_target_token[i] = accept_tokens[i, accept_len[i]-1].
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_device_gather)");
        bool all_device_state = !all_streams.empty();
        if (all_device_state) {
            // Check all streams have device state and collect batch tensors
            std::vector<torch::Tensor> accept_tokens_slices;
            std::vector<torch::Tensor> accept_len_slices;
            accept_tokens_slices.reserve(batch_size);
            accept_len_slices.reserve(batch_size);
            for (const auto& stream : all_streams) {
                const auto& accept_tokens = stream->getAcceptTokensGpu();
                const auto& accept_len    = stream->getAcceptLenGpu();
                if (!accept_tokens.defined() || !accept_tokens.is_cuda() || !accept_len.defined()
                    || !accept_len.is_cuda()) {
                    all_device_state = false;
                    break;
                }
                accept_tokens_slices.push_back(accept_tokens.reshape({1, -1}));
                accept_len_slices.push_back(accept_len.reshape({1}));
            }
            if (all_device_state) {
                // Batch gather: [batch, propose_step+1] -> pick column [accept_len-1] per row
                bool fused = false;
#if USING_CUDA
                if (mtpFusionEnabled()) {
                    fused = tryMtpAcceptedTokenGather(accept_tokens_slices,
                                                      accept_len_slices,
                                                      pre_target_token_t,
                                                      cuda_graph::graphGetCurrentStream().stream());
                }
#endif
                if (!fused) {
                    auto accept_tokens_2d = torch::cat(accept_tokens_slices, 0);  // [batch, cols]
                    auto accept_len_batch = torch::cat(accept_len_slices, 0);     // [batch]
                    auto idx_long         = (accept_len_batch.to(torch::kInt64) - 1).reshape({(int64_t)batch_size, 1});
                    pre_target_token_t =
                        accept_tokens_2d.gather(1, idx_long).reshape({(int64_t)batch_size}).to(torch::kInt32);
                }
            }
        }
        if (!all_device_state && all_streams.empty()) {
            pre_target_token_t =
                torch::empty({(int64_t)batch_size}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        }
    }

    if (!pre_target_token_t.defined()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_sp_buffer_gather)");
        std::vector<torch::Tensor> pre_target_slices_gpu;
        pre_target_slices_gpu.reserve(batch_size);
        bool all_sp_buffer_gpu = !all_streams.empty();
        for (const auto& stream : all_streams) {
            auto sp_output_buffer = stream->getSPOutputBuffer();
            if (!sp_output_buffer || !sp_output_buffer->target_token_gpu.defined()
                || !sp_output_buffer->target_token_gpu.is_cuda()) {
                all_sp_buffer_gpu = false;
                break;
            }
            pre_target_slices_gpu.push_back(sp_output_buffer->target_token_gpu.reshape({-1}));
        }
        if (all_sp_buffer_gpu && pre_target_slices_gpu.size() == batch_size && !pre_target_slices_gpu.empty()) {
            pre_target_token_t = torch::cat(pre_target_slices_gpu, 0).to(torch::kInt32);
        }
    }

    if (!pre_target_token_t.defined()) {
        // Legacy fallback for streams without MtpAsyncDeviceState, such as old
        // PD-disaggregate init paths. Unsafe while a previous worker is in
        // flight with DROP_BROAD_SYNC=1.
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_host_fallback)");
        auto pre_target_token =
            torch::empty({(int64_t)batch_size}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        int batch_idx = 0;
        for (const auto& stream : all_streams) {
            int* propose_tokens                         = stream->getSPOutputBuffer()->tokens.data_ptr<int>();
            pre_target_token.data_ptr<int>()[batch_idx] = propose_tokens[0];
            batch_idx++;
        }
        pre_target_token_t = toCudaWithHostHold(pre_target_token, buffer_holder_);
    }
    draft_token_columns.push_back(to_cuda_i32_flat(pre_target_token_t));
    draft_token_columns.push_back(pre_propose_token_t_raw);

    // n-1 steps draft model decode
    for (int i = 0; i < propose_step_ - 1; i++) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(loop_iter=%d)", i);
        if (shouldSkipFakeStreamForStop(model_input, "draft decode loop forward")) {
            return;
        }
        RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %d/%d start, batch_size %zu", i, propose_step_ - 1, batch_size);
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        ensureModelInputsOnCuda(model_input, "draft_decode.loop_forward");
        logMtpDecodeModelInput("draft_decode_loop_forward_input", model_input);
        ModelBase* active_draft_model = i == 0 && use_seed_graph ? seed_decode_draft_model_.get() : draft_model_.get();
        RTP_LLM_CHECK_WITH_INFO(active_draft_model != nullptr,
                                "cold MTP indexer seed requires a captured seed decode model");
        draft_decode_model_output = std::move(active_draft_model->forward(model_input));
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        maybeOverrideLastHiddenWithMtpBuffer(draft_decode_model_output, *active_draft_model);
        logMtpDecodeModelOutput(
            "draft_decode_loop_forward_output", draft_decode_model_output, model_input.is_fake_stream);
        RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %d forward done", i);

        // sample
        speculative::MtpDraftSampleContext sample_context;
        adaptivePredict(stream_groups, i + 1, draft_decode_model_output.logits);
        if (i != propose_step_ - 2)
            sample_context.sequence_lengths = model_input.sequence_lengths;
        if (model_input.is_fake_stream) {
            sample_context.zero_tokens    = true;
            sample_context.hidden_to_zero = draft_decode_model_output.all_hidden_states;
        }
        auto fast_topk_sampler_output =
            fast_topk_sampler_->forward(draft_decode_model_output.logits, 1, &sample_context);
        auto draft_probs = fast_topk_sampler_output.all_probs;
        auto draft_probs_reshape =
            draft_probs.defined() ? draft_probs.reshape({(int)batch_size, 1, -1}) : torch::Tensor();
        auto draft_token_ids = fast_topk_sampler_output.token_ids_int32.defined() ?
                                   fast_topk_sampler_output.token_ids_int32 :
                                   fast_topk_sampler_output.token_ids;

        if (model_input.is_fake_stream && !fast_topk_sampler_output.fake_inputs_prepared) {
            c10::InferenceMode inference_mode(true);
            draft_token_ids.zero_();
            draft_decode_model_output.all_hidden_states.zero_();
        }

        draft_token_ids = to_cuda_i32_flat(draft_token_ids);
        draft_token_columns.push_back(draft_token_ids);
        if (draft_probs_reshape.defined()) {
            draft_probs_list.push_back(draft_probs_reshape);
        }

        // update model input
        if (i != propose_step_ - 2) {
            if (fast_topk_sampler_output.next_sequence_lengths.defined()) {
                model_input.last_hidden_states = draft_decode_model_output.all_hidden_states;
                model_input.combo_tokens       = draft_token_ids.reshape({static_cast<int64_t>(batch_size)});
                model_input.sequence_lengths   = fast_topk_sampler_output.next_sequence_lengths;
            } else {
                batch_stream_processor_->updateDecodeDraftModelInput(
                    model_input, draft_decode_model_output, draft_token_ids, buffer_holder_);
            }
        }
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_decode_input)");
        // prepare spec decode input
        const auto    tokens_per_batch = static_cast<int32_t>(propose_step_ + 1);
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

        model_input.input_lengths      = std::move(input_lengths);
        model_input.prefix_lengths     = spec_prefix_lengths;
        model_input.combo_tokens       = draft_token_ids_t.reshape({(int64_t)(batch_size * (propose_step_ + 1))});
        model_input.sequence_lengths   = torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
        model_input.last_hidden_states = torch::Tensor();
        ensureModelInputsOnCuda(model_input, "draft_decode.build_spec_decode_input");
        logMtpDecodeModelInput("draft_decode_spec_input", model_input);

        // Since other tp ranks don't have streams, its combo_tokens' first token is not correct.
        // Thus, we need to broadcast the combo_tokens to other tp ranks.
        if (parallelism_config_.tp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tp_broadcast)");
            execBroadcast({{model_input.combo_tokens}, 0});
        }

        const auto& cache_cfg             = cache_manager_->cacheConfig();
        model_input.kv_block_stride_bytes = cache_cfg.kv_block_stride_bytes;
        model_input.kv_scale_stride_bytes = cache_cfg.kv_scale_stride_bytes;
    }
}

bool MtpExecutor::useStreamAsync() const {
    static const bool logged = []() {
        logCachedEnvFlag(kStreamAsyncFlag);
        return true;
    }();
    (void)logged;
    return kStreamAsyncFlag.on;
}

// REBASE CONFLICT CONTEXT(cdc1b18b6): keep source branch async device-state flag
// alongside the new base fake-stream stop checks and async prepare/drop-sync gates.
bool MtpExecutor::useAsyncDeviceState() const {
    static const bool logged = []() {
        logCachedEnvFlag(kAsyncDeviceStateFlag);
        return true;
    }();
    (void)logged;
    return kAsyncDeviceStateFlag.on;
}

bool MtpExecutor::useAsyncPrepare() const {
    static const bool logged = []() {
        logCachedEnvFlag(kAsyncPrepareFlag);
        return true;
    }();
    (void)logged;
    return kAsyncPrepareFlag.on;
}

bool MtpExecutor::useForwardOverlap() const {
    static const bool logged = []() {
        logCachedEnvFlag(kForwardOverlapFlag);
        return true;
    }();
    (void)logged;
    if (is_dspark_) {
        return useStreamAsync() && useDeviceInput() && parallelism_config_.tp_size == 1 && !is_linear_attention_model_
               && !expert_balancer_ && role_type_ == RoleType::DECODE && !warm_up_;
    }
    return kForwardOverlapFlag.on && forward_overlap_supported_ && useStreamAsync() && useDeviceInput()
           && !useAsyncPrepare() && parallelism_config_.tp_size == 1 && !is_linear_attention_model_ && !expert_balancer_
           && role_type_ == RoleType::DECODE && !warm_up_;
}

bool MtpExecutor::useDropBroadSync() const {
    static const bool logged = []() {
        logCachedEnvFlag(kDropBroadSyncFlag);
        return true;
    }();
    (void)logged;
    return kDropBroadSyncFlag.on;
}

void MtpExecutor::publishSyncMtpDeviceState(const StreamGroups&                          stream_groups,
                                            const speculative::SpeculativeSamplerOutput& spec_decode_output,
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
    torch::Tensor propose_tokens_all = to_cuda_i32(draft_prefill_output.sampler_output.token_ids);
    torch::Tensor draft_all_probs_full =
        draft_prefill_output.sampler_output.all_probs.defined() ?
            toCudaWithHostHold(draft_prefill_output.sampler_output.all_probs, buffer_holder_) :
            torch::Tensor();
    torch::Tensor draft_all_hidden_full =
        draft_prefill_output.model_output.all_hidden_states.defined() ?
            toCudaWithHostHold(draft_prefill_output.model_output.all_hidden_states, buffer_holder_) :
            torch::Tensor();
    torch::Tensor mtp_indexer_topk_full =
        draft_prefill_output.model_output.mtp_indexer_topk.defined() ?
            toCudaInt32WithHostHold(draft_prefill_output.model_output.mtp_indexer_topk, buffer_holder_) :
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
    torch::Tensor last_hidden_all, selected_tokens_all;
    bool          fused_state = false;
#if USING_CUDA
    if (mtpFusionEnabled() && propose_step_ > 1) {
        fused_state = tryMtpPublishState(accept_len_all,
                                         accept_tokens_all,
                                         torch::Tensor(),
                                         draft_all_hidden_full,
                                         propose_step_ + 1,
                                         next_seq_len_owned,
                                         selected_tokens_all,
                                         last_hidden_all,
                                         cuda_graph::graphGetCurrentStream().stream());
    }
#endif
    const auto stream_hidden_len = static_cast<int64_t>(propose_step_ + 1);
    if (!fused_state && propose_step_ > 1 && draft_all_hidden_full.defined()) {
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

    std::shared_ptr<GenerateStream::MtpBatchDeviceState> batch_state;
    if (mtpFusionEnabled()) {
        batch_state                  = std::make_shared<GenerateStream::MtpBatchDeviceState>();
        batch_state->next_lengths    = next_seq_len_owned;
        batch_state->propose_tokens  = propose_tokens_all;
        batch_state->selected_tokens = selected_tokens_all;
        batch_state->hidden_states   = last_hidden_all;
    }
    // Assign per-stream views
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.batch             = batch_state;
        state.batch_row         = idx;
        state.accept_len_gpu    = accept_len_all.narrow(0, idx, 1);
        state.accept_tokens_gpu = accept_tokens_all.narrow(0, idx, 1);
        state.propose_tokens_gpu =
            propose_tokens_all.defined() ? propose_tokens_all.narrow(0, idx, 1) : torch::Tensor();
        state.next_seq_len_gpu       = next_seq_len_owned.narrow(0, idx, 1);
        state.last_hidden_states_gpu = last_hidden_all.defined() ? last_hidden_all.narrow(0, idx, 1) : torch::Tensor();
        state.mtp_indexer_topk_gpu =
            mtp_indexer_topk_full.defined() ? mtp_indexer_topk_full.narrow(0, idx, 1) : torch::Tensor();

        const auto next_batch_size = stream->nextBatchSize();
        if (draft_probs_all.defined() && next_batch_size > 0) {
            state.draft_all_probs_gpu = draft_probs_all.narrow(0, probs_batch_off, next_batch_size);
        }

        state.last_real_seq_len = stream->seqLength();
        state.next_real_seq_len = state.last_real_seq_len;
        // REBASE CONFLICT CONTEXT(b08feda05): source branch published
        // per-stream GPU mirrors into `SpeculativeExecutorStreamOutput`.
        // New base computes the same values in batch above; publish views from
        // the batch state to keep cudagraph graft prefill on device.
        auto sp_output_buffer = stream->getSPOutputBuffer();
        if (sp_output_buffer) {
            if (fused_state) {
                sp_output_buffer->target_token_gpu = selected_tokens_all.narrow(0, idx, 1);
            } else {
                auto target_idx = (state.accept_len_gpu - 1).to(torch::kLong);
                sp_output_buffer->target_token_gpu =
                    state.accept_tokens_gpu.squeeze(0).index_select(0, target_idx).to(torch::kInt32);
            }
            sp_output_buffer->propose_tokens_gpu = state.propose_tokens_gpu;
        }
        stream->setMtpAsyncDeviceState(std::move(state));

        probs_batch_off += next_batch_size;
        ++idx;
    }
}

absl::Status MtpExecutor::dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                              const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                              MtpTargetLogprobs                            target_logprobs,
                                              MergedOutput                                 draft_prefill_output,
                                              std::shared_ptr<torch::Event>                rejection_event,
                                              std::shared_ptr<torch::Event>                draft_event,
                                              std::shared_ptr<MtpForwardClaims>            forward_claims) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output_async)");
    if (forward_claims) {
        forward_claims->done = draft_event;
    }

    const auto& accept_len_gpu_all     = spec_decode_output.accept_len;
    const auto& accept_tokens_gpu_all  = spec_decode_output.accept_tokens;
    const auto& propose_tokens_gpu_all = draft_prefill_output.sampler_output.token_ids;
    const auto& draft_all_hidden_full  = draft_prefill_output.model_output.all_hidden_states;
    const auto& draft_all_probs_full   = draft_prefill_output.sampler_output.all_probs;
    const auto& mtp_indexer_topk_full  = draft_prefill_output.model_output.mtp_indexer_topk;

    auto       all_streams = stream_groups.allStreams();
    const auto batch_size  = static_cast<int64_t>(all_streams.size());

    // --- Batch-level ops ---

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    torch::Tensor prev_seq_len_all;
    torch::Tensor next_seq_len_all;
    torch::Tensor hidden_idx_all;
    torch::Tensor last_hidden_all, selected_tokens_all;
    bool          fused_state = false;
    if (accept_len_gpu_all.defined() && batch_size > 0) {
        // Build prev_seq_len per-stream: use device state when available,
        // fall back to host seqLength for new streams without device state.
        std::vector<torch::Tensor>  prev_slices;
        std::vector<const int32_t*> previous_rows;
        prev_slices.reserve(batch_size);
        previous_rows.reserve(batch_size);
        bool mapped_lengths = mtpFusionEnabled();
        for (const auto& stream : all_streams) {
            const auto& gpu_val = stream->getNextSeqLenGpu();
            if (gpu_val.defined() && gpu_val.is_cuda()) {
                prev_slices.push_back(gpu_val.dim() == 1 ? gpu_val : gpu_val.reshape({1}));
                const auto& state = stream->getMtpAsyncDeviceState();
                const auto& owner = state.batch;
                if (owner && state.batch_row >= 0 && owner->next_lengths.defined() && owner->next_lengths.is_cuda()
                    && owner->next_lengths.scalar_type() == torch::kInt32 && owner->next_lengths.is_contiguous()
                    && owner->next_lengths.dim() == 1 && state.batch_row < owner->next_lengths.numel()
                    && owner->next_lengths.device() == accept_len_gpu_all.device()) {
                    previous_rows.push_back(owner->next_lengths.data_ptr<int32_t>() + state.batch_row);
                } else if (gpu_val.scalar_type() == torch::kInt32 && gpu_val.is_contiguous() && gpu_val.numel() == 1
                           && gpu_val.device() == accept_len_gpu_all.device()) {
                    previous_rows.push_back(gpu_val.data_ptr<int32_t>());
                } else {
                    mapped_lengths = false;
                }
            } else {
                mapped_lengths = false;
                prev_slices.push_back(torch::tensor({static_cast<int32_t>(stream->seqLength())}, cuda_i32));
            }
        }
        if (!mapped_lengths) {
            previous_rows.clear();
            prev_seq_len_all =
                mtpFusionEnabled() && prev_slices.size() == 1 ? prev_slices.front() : torch::cat(prev_slices, 0);
        }

        auto accept_len_i32 = accept_len_gpu_all.to(torch::kInt32);
#if USING_CUDA
        if (mtpFusionEnabled() && propose_step_ > 1) {
            fused_state = tryMtpPublishState(accept_len_i32,
                                             accept_tokens_gpu_all,
                                             prev_seq_len_all,
                                             draft_all_hidden_full,
                                             propose_step_ + 1,
                                             next_seq_len_all,
                                             selected_tokens_all,
                                             last_hidden_all,
                                             at::cuda::getCurrentCUDAStream().stream(),
                                             previous_rows);
        }
        if (!fused_state) {
            if (!prev_seq_len_all.defined())
                prev_seq_len_all = torch::cat(prev_slices, 0);
            next_seq_len_all = torch::empty({batch_size}, cuda_i32);
            hidden_idx_all   = torch::empty({batch_size}, cuda_i64);
            invokeMtpDispatchStatePrepare(accept_len_i32,
                                          prev_seq_len_all,
                                          next_seq_len_all,
                                          hidden_idx_all,
                                          batch_size,
                                          at::cuda::getCurrentCUDAStream().stream());
        }
#else
        if (!prev_seq_len_all.defined())
            prev_seq_len_all = torch::cat(prev_slices, 0);
        next_seq_len_all = prev_seq_len_all + accept_len_i32;
        hidden_idx_all   = (accept_len_i32.to(torch::kInt64) - 1);
#endif
    }

    // 2. Batch gather hidden states (1 gather op instead of N index_selects)
    const auto stream_hidden_len = static_cast<int64_t>(propose_step_ + 1);
    if (!fused_state && propose_step_ > 1 && draft_all_hidden_full.defined()) {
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

    std::shared_ptr<GenerateStream::MtpBatchDeviceState> batch_state;
    if (mtpFusionEnabled()) {
        batch_state                  = std::make_shared<GenerateStream::MtpBatchDeviceState>();
        batch_state->next_lengths    = next_seq_len_all;
        batch_state->propose_tokens  = propose_tokens_gpu_all;
        batch_state->selected_tokens = selected_tokens_all;
        batch_state->hidden_states   = last_hidden_all;
    }
    // Reuse this round's owned batch storage in bookkeeping. In particular,
    // do not re-read mutable per-stream state from the worker or retain views
    // into graph output buffers that the next forward can overwrite.
    MtpDecodeDispatchSnapshot dispatch_snapshot;
    if (fused_state) {
        // The fused publisher already selected target tokens and hidden rows.
        // hidden_idx_all is intentionally not allocated on this path.
        dispatch_snapshot.all_probs          = draft_probs_all;
        dispatch_snapshot.last_hidden_states = last_hidden_all;
        dispatch_snapshot.target_tokens      = selected_tokens_all;
        dispatch_snapshot.ready              = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        dispatch_snapshot.ready->record(cuda_graph::graphGetCurrentStream());
    } else {
        dispatch_snapshot = makeMtpDecodeDispatchSnapshot(
            draft_probs_all, last_hidden_all, accept_tokens_gpu_all.narrow(0, 0, batch_size), hidden_idx_all);
    }
    // The batch device-state layout has one row per request. Preserve the
    // legacy worker for nonstandard/multi-output callers instead of imposing
    // a new restriction on those dispatch paths.
    dispatch_snapshot.compact_point_mass = fast_topk_sampler_->compactPointMassEnabled() && !draft_probs_all.defined();
    const bool reuse_dispatch_snapshot =
        (dispatch_snapshot.compact_point_mass
         || (draft_probs_all.defined() && draft_probs_all.is_cuda() && draft_probs_all.dim() == 2
             && draft_probs_all.size(0) == batch_size))
        && (propose_step_ <= 1 || (last_hidden_all.defined() && last_hidden_all.is_cuda()))
        && std::all_of(
            all_streams.begin(), all_streams.end(), [](const auto& stream) { return stream->nextBatchSize() == 1; });

    // 4. Assign per-stream views (narrow is metadata-only, no kernel launch)
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.batch                  = batch_state;
        state.batch_row              = idx;
        state.accept_len_gpu         = accept_len_gpu_all.narrow(0, idx, 1);
        state.accept_tokens_gpu      = accept_tokens_gpu_all.narrow(0, idx, 1);
        state.propose_tokens_gpu     = propose_tokens_gpu_all.narrow(0, idx, 1);
        state.next_seq_len_gpu       = next_seq_len_all.narrow(0, idx, 1);
        state.last_hidden_states_gpu = last_hidden_all.defined() ? last_hidden_all.narrow(0, idx, 1) : torch::Tensor();
        state.mtp_indexer_topk_gpu =
            mtp_indexer_topk_full.defined() ? mtp_indexer_topk_full.narrow(0, idx, 1) : torch::Tensor();

        const auto next_batch_size = stream->nextBatchSize();
        if (draft_probs_all.defined() && next_batch_size > 0) {
            state.draft_all_probs_gpu = draft_probs_all.narrow(0, probs_batch_off, next_batch_size);
        }

        state.last_real_seq_len = stream->seqLength();
        state.next_real_seq_len = state.last_real_seq_len + static_cast<int>(propose_step_ + 1);
        // The accepted token is gathered once for the batch, not with three
        // tiny GPU operations (subtract/cast/index_select) per request.
        auto sp_output_buffer = stream->getSPOutputBuffer();
        if (sp_output_buffer) {
            sp_output_buffer->target_token_gpu   = dispatch_snapshot.target_tokens.narrow(0, idx, 1);
            sp_output_buffer->propose_tokens_gpu = state.propose_tokens_gpu;
        }
        stream->setMtpAsyncDeviceState(std::move(state));

        probs_batch_off += next_batch_size;
        ++idx;
    }

    // --- Launch async worker (unchanged) ---
    auto* processor            = batch_stream_processor_.get();
    auto  spec_decode_copy     = spec_decode_output;
    auto  target_logprobs_copy = std::move(target_logprobs);
    auto  draft_prefill_copy   = std::move(draft_prefill_output);
    auto  stream_groups_copy   = stream_groups;

    auto streams_for_inc = stream_groups_copy.allStreams();
    for (auto& s : streams_for_inc) {
        s->incPendingAsyncBookkeeping();
    }

    spec_bookkeeping_runner_.launch([processor,
                                     stream_groups_copy   = std::move(stream_groups_copy),
                                     spec_decode_copy     = std::move(spec_decode_copy),
                                     target_logprobs_copy = std::move(target_logprobs_copy),
                                     draft_prefill_copy   = std::move(draft_prefill_copy),
                                     rejection_event,
                                     draft_event,
                                     dispatch_snapshot = std::move(dispatch_snapshot),
                                     reuse_dispatch_snapshot,
                                     forward_claims = std::move(forward_claims)]() mutable {
        // Release before AsyncRunner reports this task complete, including when
        // dispatch throws. Waiting happens on this worker, never the launch path.
        auto forward_guard = std::move(forward_claims);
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

        // Move into dispatch so the worker closure itself does not retain the
        // full target tensor after selected-row statistics have been produced.
        auto status = processor->dispatchDecode(stream_groups_copy,
                                                spec_decode_copy,
                                                draft_prefill_copy,
                                                std::move(target_logprobs_copy),
                                                reuse_dispatch_snapshot ? &dispatch_snapshot : nullptr);
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", status.ToString().c_str());
        }

        // REBASE CONFLICT CONTEXT(518707c73): keep source branch targeted
        // stream/event ordering for linear-attention KV swaps after the new base
        // async dispatch worker finishes specUpdate/swapLinearBlocks.
        for (auto& stream : worker_streams) {
            auto event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            event->record(cuda_graph::graphGetCurrentStream());
            stream->setPendingSwapDoneEvent(std::static_pointer_cast<void>(event));
        }
    });

    return absl::OkStatus();
}

}  // namespace rtp_llm

namespace rtp_llm {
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
    return dspark_sampler_->sampleDSparkDraft(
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
        dspark_confidence_temperature_,
        dspark_confidence_bf16_output_);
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
    RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ <= static_cast<double>(propose_step_),
                            "DSpARK draft budget exceeds proposal width");
    RTP_LLM_CHECK_WITH_INFO(static_cast<size_t>(stream_groups.size())
                                <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) / propose_step_,
                            "DSpARK batch draft budget overflow");
    if (!dspark_adaptive_budget_) {
        resolveFixedDSparkBudget(plan, stream_groups.size());
        return plan;
    }

    const auto decision     = dspark_adaptive_budget_->choose(plan.request_ids);
    plan.budget_per_request = decision.budget_per_request;
    plan.draft_budget =
        decision.budget_per_request == static_cast<int64_t>(propose_step_) ? -1 : decision.total_draft_budget;
    if (dspark_last_budget_batch_ != static_cast<int64_t>(stream_groups.size())
        || dspark_last_budget_ != decision.budget_per_request) {
        RTP_LLM_LOG_INFO("[dspark-budget] batch=%zu gamma=%zu budget=%d draft_rows=%ld query_rows=%ld "
                         "exploring=%d expected_tokens=%.4f estimated_round_ms=%.4f capture_budget=%g",
                         stream_groups.size(),
                         propose_step_,
                         decision.budget_per_request,
                         decision.total_draft_budget,
                         static_cast<int64_t>(stream_groups.size()) + decision.total_draft_budget,
                         decision.exploring,
                         decision.expected_tokens,
                         decision.estimated_ms,
                         dspark_verify_budget_);
        dspark_last_budget_batch_ = stream_groups.size();
        dspark_last_budget_       = decision.budget_per_request;
    }
    return plan;
}

void MtpExecutor::resolveFixedDSparkBudget(DSparkVerifyPlan& plan, int64_t batch) const {
    plan.budget_per_request = dspark_verify_budget_;
    if (dspark_packed_verify_) {
        const auto target = model_->capturedDSparkCapacity(batch);
        const auto commit =
            sp_prefill_draft_model_ ? sp_prefill_draft_model_->capturedDSparkCapacity(batch) : std::nullopt;
        if (target || commit) {
            RTP_LLM_CHECK_WITH_INFO(target && commit && *target == *commit,
                                    "DSpARK target/commit captured capacity must agree before proposal");
            plan.capacity = makeDSparkCapacityPlan(*target, batch, propose_step_);
            RTP_LLM_CHECK_WITH_INFO(plan.capacity.has_value(), "DSpARK captured capacity is invalid");
            plan.draft_budget = plan.capacity->draftBudget();
            return;
        }
    }
    if (dspark_verify_budget_ == static_cast<double>(propose_step_)) {
        plan.draft_budget = -1;
        return;
    }
    // The table covers FIFO admission and every batch size accepted by the batch-decode scheduler.
    RTP_LLM_CHECK_WITH_INFO(!dspark_draft_rows_by_batch_.empty()
                                || dspark_verify_budget_ == std::floor(dspark_verify_budget_),
                            "fractional DSpark budgets require the parser's exact per-batch row table");
    plan.draft_budget = dspark_draft_rows_by_batch_.empty() ? batch * static_cast<int64_t>(dspark_verify_budget_) :
                                                              dspark_draft_rows_by_batch_.at(batch);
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

    const bool all_fake = isTpRank0() && proposal_input.is_fake_stream && [&stream_groups]() {
        const auto streams = stream_groups.allStreams();
        return !streams.empty() && std::all_of(streams.begin(), streams.end(), [](const auto& stream) {
            return stream->isFakeStream();
        });
    }();
    if (all_fake && dspark_packed_verify_ && dspark_confidence_mode_ == "bounded" && role_type_ == RoleType::DECODE
        && dspark_verify_budget_ >= 0 && dspark_verify_budget_ < propose_step_) {
        const int64_t batch = proposal_input.input_lengths.size(0);
        if (!dspark_draft_rows_by_batch_.empty()) {
            resolveFixedDSparkBudget(verify_plan, batch);
        } else {
            // Integer banks retain their original fixed-width idle-rank layout.
            verify_plan.draft_budget = batch * static_cast<int64_t>(dspark_verify_budget_);
        }
    }

    const auto& draft_cache_cfg            = cache_manager_->getMTPModuleCacheConfig(0);
    proposal_input.kv_block_stride_bytes   = draft_cache_cfg.kv_block_stride_bytes;
    proposal_input.kv_scale_stride_bytes   = draft_cache_cfg.kv_scale_stride_bytes;
    proposal_input.kv_cache_layer_to_group = draft_kv_cache_layer_to_group;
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
        draft_sampler_output = sampleDSparkDraft(
            stream_groups,
            propose_output.logits,
            round_state.anchors,
            dspark_confidence_mode_ != "off" ? propose_output.dspark_confidence_hidden_logits : torch::Tensor());
        if (all_fake) {
            draft_sampler_output.token_ids.zero_();
        }
        if (all_fake && verify_plan.draft_budget >= 0) {
            const int64_t batch = proposal_input.input_lengths.size(0);
            // Balance the host-known total across dummy requests. The extra rows
            // occupy a prefix so no sampler output or device length is read.
            const auto extra                         = verify_plan.draft_budget % batch;
            draft_sampler_output.valid_draft_lengths = torch::full(
                {batch}, verify_plan.draft_budget / batch, round_state.anchors.options().dtype(torch::kInt32));
            if (extra) {
                draft_sampler_output.valid_draft_lengths.narrow(0, 0, extra).add_(1);
            }
        } else if (verify_plan.draft_budget >= 0 && !dspark_packed_verify_) {
            // Packed verification plans prefixes together with its final
            // inputs in prepareDSparkBoundedTargetVerifyModelInput. The host
            // budget and identity order were already frozen before sampling.
            auto order_cpu = torch::tensor(verify_plan.stable_order, torch::kInt64).pin_memory();
            buffer_holder_.hold_host(order_cpu);
            auto order = order_cpu.to(draft_sampler_output.confidence_rates.device(), /*non_blocking=*/true);
            draft_sampler_output.valid_draft_lengths = speculative::DSparkSampler::buildValidDraftLengths(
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
                                           static_cast<int>(plan.budget_per_request),
                                           std::move(cpu),
                                           plan.start_event,
                                           std::move(finish_event),
                                           std::move(ready)});
}

}  // namespace rtp_llm

namespace rtp_llm {

bool MtpExecutor::finishDSparkPrefillCachePublication(const GptModelInputs&               input,
                                                      const std::list<GenerateStreamPtr>& streams) {
    if (!is_dspark_ || input.warmup || !input.pd_separation)
        return true;
    const auto error = mtp::finishDSparkCachePublication(model_.get(),
                                                         sp_prefill_draft_model_.get(),
                                                         parallelism_config_,
                                                         dspark_cache_store_sync_stream_,
                                                         dspark_cache_store_status_);
    (void)streams;
    if (!error.empty()) {
        // This base has no per-request publication lease. A timeout does not
        // prove that a cache writer stopped reading request KV, so returning
        // an error and releasing the pages would permit use-after-recycle.
        RTP_LLM_LOG_ERROR("DSpark cache publication cannot prove KV safety; stopping this worker: %s", error.c_str());
        std::terminate();
    }
    return true;
}

absl::Status MtpExecutor::decodeDSparkStep(const std::list<GenerateStreamPtr>& streams, MtpMetricsCollector& metrics) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.dspark_decode_step");
    const int64_t                     start_us = autil::TimeUtility::currentTimeInMicroSeconds();
    GptModelInputs                    input;
    std::optional<StreamGroups>       gathered_groups;
    std::shared_ptr<MtpForwardClaims> claims;
    bool                              overlapped = false;
    if (isTpRank0() && useForwardOverlap() && !streams.empty()) {
        auto attempt = std::make_shared<MtpForwardClaims>();
        for (const auto& stream : streams) {
            if (stream->isFakeStream() || !stream->tryAcquireMtpForwardClaim())
                break;
            attempt->streams.push_back(stream);
        }
        if (attempt->streams.size() == streams.size()) {
            attempt->submitted = true;
            auto prepared      = batch_stream_processor_->tryGatherDecodeForwardInput(streams, buffer_holder_, true);
            if (prepared) {
                input = std::move(*prepared);
                gathered_groups.emplace(streams, /*mtp_forward_only=*/true);
                claims     = std::move(attempt);
                overlapped = true;
            }
        }
    }
    if (!overlapped) {
        // A new PD stream needs only its target anchor. It has no autoregressive
        // draft probabilities or hidden-state chain to initialize from RPC.
        waitPreviousBookkeepingAndKvSwaps(streams);
        gathered_groups.emplace(streams);
        auto gathered = batch_stream_processor_->gatherDecodeModelInput(*gathered_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(gathered);
        input = std::move(gathered.value());
    }
    StreamGroups groups = std::move(*gathered_groups);
    if (isTpRank0())
        input.skip_run = streams.empty() && !enable_ffn_disaggregate_;
    tpSyncModelInputs(input, parallelism_config_);
    if (input.skip_run)
        return absl::OkStatus();

    // Receiver ranks start profiling after the same skip decision as rank 0.
    ProfileStepGuard profile_guard(profile_step_start_, profile_step_finish_);
    metrics.not_skip = true;
    releaseAllModelBuffers();
    DSparkRoundState round;
    auto             proposal = input;
    if (isTpRank0()) {
        round = batch_stream_processor_->buildDSparkRoundState(groups, input, buffer_holder_);
        batch_stream_processor_->prepareDSparkProposeModelInput(round, proposal, buffer_holder_);
        ensureModelInputsOnCuda(proposal, "dspark.proposal");
    }
    tpSyncModelInputs(proposal, parallelism_config_);
    const int64_t            batch      = proposal.input_lengths.numel();
    int64_t                  forward_us = 0;
    SamplerOutput            draft;
    auto                     plan = runDSparkProposal(proposal, groups, round, draft, forward_us);
    DSparkPackedTargetLayout packed;
    if (isTpRank0()) {
        const bool force_packed = plan.capacity.has_value() || !dspark_draft_rows_by_batch_.empty();
        if (dspark_packed_verify_ && plan.draft_budget >= 0 && !draft.valid_draft_lengths.defined()) {
            packed = prepareDSparkBoundedTargetVerifyModelInput(propose_step_,
                                                                round,
                                                                input,
                                                                draft.token_ids,
                                                                draft.confidence_rates,
                                                                plan.stable_order,
                                                                plan.draft_budget,
                                                                buffer_holder_,
                                                                draft.valid_draft_lengths,
                                                                &draft.token_ids,
                                                                force_packed);
        } else if (dspark_packed_verify_ && draft.valid_draft_lengths.defined()) {
            packed = prepareDSparkPackedTargetVerifyModelInput(propose_step_,
                                                               round,
                                                               input,
                                                               draft.token_ids,
                                                               draft.valid_draft_lengths,
                                                               plan.draft_budget,
                                                               buffer_holder_,
                                                               &draft.token_ids,
                                                               force_packed);
        } else {
            prepareDSparkTargetVerifyModelInput(
                propose_step_, round, input, draft.token_ids, buffer_holder_, &draft.token_ids);
        }
        input.is_packed_target_verify = packed.packed_to_dense.defined();
        if (plan.capacity) {
            RTP_LLM_CHECK_WITH_INFO(input.is_packed_target_verify
                                        && input.combo_tokens.numel() == plan.capacity->query_rows
                                        && input.input_lengths.numel() == plan.capacity->real_batch,
                                    "DSpark target rows differ from the capacity frozen before proposal");
        }
    }
    const auto& target_cache      = cache_manager_->cacheConfig();
    input.kv_block_stride_bytes   = target_cache.kv_block_stride_bytes;
    input.kv_scale_stride_bytes   = target_cache.kv_scale_stride_bytes;
    input.kv_cache_layer_to_group = target_kv_cache_layer_to_group;
    input.is_target_verify        = true;
    tpSyncModelInputs(input, parallelism_config_);
    ensureModelInputsOnCuda(input, "dspark.target_verify");
    if (useAsyncPrepare()) {
        auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        ready->record(cuda_graph::graphGetCurrentStream());
        target_verify_prepare_runner_.launch([this, prepared = input, ready]() mutable {
            ready->block(cuda_graph::graphGetCurrentStream());
            model_->prepareAttentionInputs(prepared);
        });
        target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
    const int64_t target_start = autil::TimeUtility::currentTimeInMicroSeconds();
    auto          output       = runTargetVerifyForward(input, groups);
    forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - target_start;
    if (expert_balancer_)
        expert_balancer_->stepForward(*model_, metrics.executor_collector);

    // Commit consumes the target's rank-local pre-norm features at exactly the
    // verified positions. Rejection never shifts or shortens these writes.
    // Graph replay returns the active instance's feature slice. The Python
    // getter can still refer to the final instance used during capture.
    auto features = output.mtp_target_hidden_states;
    if (!features.defined() || features.numel() == 0) {
        features = model_->getMtpTargetHiddenStates(input.combo_tokens.numel());
    }
    RTP_LLM_CHECK_WITH_INFO(features.defined() && features.numel() > 0,
                            "DSpark target must expose its feature handoff buffer");
    auto commit_input = input;
    batch_stream_processor_->updateDecodePostDSparkCommitInput(commit_input, features, batch);
    const auto& draft_cache              = cache_manager_->getMTPModuleCacheConfig(0);
    commit_input.kv_block_stride_bytes   = draft_cache.kv_block_stride_bytes;
    commit_input.kv_scale_stride_bytes   = draft_cache.kv_scale_stride_bytes;
    commit_input.kv_cache_layer_to_group = draft_kv_cache_layer_to_group;
    const bool prepare_commit            = useAsyncPrepare();
    if (prepare_commit) {
        auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        ready->record(cuda_graph::graphGetCurrentStream());
        draft_prefill_prepare_runner_.launch([this, prepared = commit_input, ready]() mutable {
            ready->block(cuda_graph::graphGetCurrentStream());
            sp_prefill_draft_model_->prepareAttentionInputs(prepared);
        });
    }
    // Always join the preparation task, including when grammar or sampling
    // throws. Otherwise a later round could reuse the wrapper while its prior
    // attention metadata is still being written by the worker.
    auto prepare_guard = std::shared_ptr<void>(nullptr, [this, prepare_commit](void*) {
        if (prepare_commit) {
            try {
                draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("DSpark commit prepare drain failed: %s", e.what());
            }
        }
    });

    if (overlapped) {
        waitPreviousBookkeepingAndKvSwaps(streams);
        for (const auto& stream : streams)
            stream->step();
        groups = StreamGroups(streams);
    }
    speculative::SpeculativeSamplerOutput accepted;
    MtpTargetLogprobs                     logprobs;
    if (isTpRank0() && !input.is_fake_stream) {
        auto sampler_output = output;
        if (packed.packed_to_dense.defined()) {
            // Preserve the target branch's sampler contracts. Only model and
            // feature-commit execution is packed; omitted sampling rows cannot
            // be accepted because rejection consumes valid_draft_lengths.
            sampler_output.logits = torch::zeros(
                {batch * static_cast<int64_t>(propose_step_ + 1), output.logits.size(-1)}, output.logits.options());
            sampler_output.logits.index_copy_(0, packed.packed_to_dense, output.logits);
        }
        if (groups.needReturnLogProbs()) {
            logprobs = captureMtpDecodeTargetLogprobs(sampler_output.logits, groups.maxTopLogProbs(), vocab_size_);
            // The next target graph can replay before this worker finalizes
            // logprobs. Keep immutable logits, independent of graph storage.
            if (!packed.packed_to_dense.defined())
                logprobs.raw_logits = logprobs.raw_logits.clone();
        }
        SpecLogitsVerifyRunner::LaunchResult spec_result;
        if (hasSpecLogitsProcessor(streams, /*skip_finished=*/overlapped)) {
            auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            ready->record(cuda_graph::graphGetCurrentStream());
            const auto tokens = packed.dense_tokens.defined() ?
                                    packed.dense_tokens :
                                    input.combo_tokens.reshape({batch, static_cast<int64_t>(propose_step_ + 1)});
            spec_result       = buildSpecLogitsVerifyInline(streams, tokens, ready, overlapped);
        }
        CHECK_AND_RETURN_REF(sampler_input,
                             batch_stream_processor_->gatherSpecSamplerInput(
                                 groups, input, sampler_output, spec_result, false, draft.token_ids, false, false));
        holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
        auto target = sampler_->forward(sampler_input);
        RTP_LLM_CHECK_WITH_INFO(!target.deferred_token_sampling, "DSpark requires materialized target probabilities");
        if (target.all_probs.defined()) {
            target.all_probs =
                target.all_probs.reshape({batch, static_cast<int64_t>(propose_step_ + 1), target.all_probs.size(-1)});
            if (target.all_probs_indices.defined())
                target.all_probs_indices = target.all_probs_indices.reshape_as(target.all_probs);
        }
        accepted = dspark_sampler_->forward(groups.allStreams(), draft, target);
        if (sampler_input.spec_cap_gpu.defined()) {
            // DSpark graph results can arrive on a dedicated D2H stream. The
            // generic cap helper re-records this event on the compute stream;
            // join the original copy before replacing its completion proof.
            accepted.transfer_done_event->block(cuda_graph::graphGetCurrentStream());
        }
        applySpecLogitsAcceptLenCap(sampler_input, target, accepted, batch, propose_step_);
    }
    if (prepare_commit)
        draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    prepare_guard.reset();
    const auto commit_start = autil::TimeUtility::currentTimeInMicroSeconds();
    sp_prefill_draft_model_->forward(commit_input);
    forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - commit_start;
    auto commit_done = plan.start_event ?
                           std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT) :
                           std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    commit_done->record(cuda_graph::graphGetCurrentStream());
    if (claims)
        claims->done = commit_done;
    if (plan.start_event)
        stageDSparkBudgetObservation(plan, draft.confidence_rates, commit_done);
    metrics.executor_collector.model_forward_us += forward_us;
    if (!isTpRank0() || warm_up_ || streams.empty() || input.is_fake_stream)
        return absl::OkStatus();
    if (metrics_reporter_ || groups.needFrontendMetricStreaming()) {
        collectDecodeMetrics(groups, *accepted.transfer_done_event, accepted, metrics);
        // Accepted tokens are reported one round later. Save this frozen
        // denominator alongside that round, never beside the previous count.
        metrics_accept_len_verify_token_num_ =
            plan.draft_budget >= 0 ? plan.draft_budget : batch * static_cast<int64_t>(propose_step_);
    }
    const auto elapsed               = autil::TimeUtility::currentTimeInMicroSeconds() - start_us;
    metrics.generate_execute_time_us = elapsed;
    groups.addGenerateExecuteTimeUs(elapsed);
    if (metrics.sp_engine_collector.total_accepted_token_num > 0)
        groups.addFrontendGenerateExecuteMetrics(elapsed, metrics.sp_engine_collector.total_accepted_token_num);
    if (isKmonMetricReportingEnabled() && metrics_reporter_) {
        for (const auto& stream : groups.allStreams()) {
            if (!stream->isFakeStream() && stream->generateConfig()->frontend_metric_streaming) {
                auto owner = std::dynamic_pointer_cast<NormalGenerateStream>(stream);
                if (owner) {
                    metrics.frontend_tpot_sample = owner->beginFrontendSpTpotSample();
                    break;
                }
            }
        }
    }
    return dispatchDSparkDecode(
        groups, accepted, std::move(logprobs), round, std::move(commit_done), std::move(claims));
}

absl::Status MtpExecutor::dispatchDSparkDecode(const StreamGroups&                          groups,
                                               const speculative::SpeculativeSamplerOutput& output,
                                               MtpTargetLogprobs                            logprobs,
                                               const DSparkRoundState&                      round,
                                               std::shared_ptr<torch::Event>                commit_done,
                                               std::shared_ptr<MtpForwardClaims>            claims) {
    const auto streams = groups.allStreams();
    // Reject graph outputs are borrowed until the next replay. A dispatch owns
    // independent device allocations even while its CPU bookkeeping overlaps.
    auto owned           = output;
    owned.accept_len     = output.accept_len.clone();
    owned.accept_tokens  = output.accept_tokens.clone();
    auto    next_lengths = (round.committed_ends + 1 + owned.accept_len).to(torch::kInt32);
    int64_t row          = 0;
    for (const auto& stream : streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.accept_len_gpu    = owned.accept_len.narrow(0, row, 1);
        state.accept_tokens_gpu = owned.accept_tokens.narrow(0, row, 1);
        state.next_seq_len_gpu  = next_lengths.narrow(0, row, 1);
        state.last_real_seq_len = stream->seqLength();
        state.next_real_seq_len = state.last_real_seq_len + static_cast<int>(propose_step_ + 1);
        stream->setMtpAsyncDeviceState(std::move(state));
        ++row;
    }
    auto snapshot = makeMtpDecodeDispatchSnapshot({}, {}, owned.accept_tokens, owned.accept_len.to(torch::kInt64) - 1);
    snapshot.compact_point_mass = true;
    // The event above covers commit KV; snapshot.ready also covers the owned
    // published state and all target-token slices used by the worker.
    auto dispatch = [processor = batch_stream_processor_.get(),
                     groups,
                     owned,
                     logprobs = std::move(logprobs),
                     commit_done,
                     snapshot = std::move(snapshot)]() mutable {
        commit_done->synchronize();
        snapshot.ready->block(cuda_graph::graphGetCurrentStream());
        const auto status = processor->dispatchDecode(groups, owned, MergedOutput{}, std::move(logprobs), &snapshot);
        if (!status.ok())
            throw std::runtime_error(status.ToString());
    };
    if (!useStreamAsync()) {
        dispatch();
        return absl::OkStatus();
    }
    for (const auto& stream : streams)
        stream->incPendingAsyncBookkeeping();
    auto release = std::shared_ptr<void>(nullptr, [streams, commit_done](void*) {
        // Also drains on an exception before normal dispatch. Claims cannot be
        // released until the final feature-KV write has actually completed.
        try {
            commit_done->synchronize();
        } catch (...) {
            std::terminate();
        }
        for (const auto& stream : streams)
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
    });
    spec_bookkeeping_runner_.launch(
        [dispatch = std::move(dispatch), release = std::move(release), claims = std::move(claims)]() mutable {
            // Release before AsyncRunner announces completion, also on throw.
            auto release_guard = std::move(release);
            auto claims_guard  = std::move(claims);
            dispatch();
        });
    return absl::OkStatus();
}

}  // namespace rtp_llm
