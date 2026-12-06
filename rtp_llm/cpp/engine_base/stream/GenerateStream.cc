#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <map>
#include <typeinfo>
#include <ATen/Generator.h>
#if defined(USING_CUDA) || defined(USING_ROCM)
#include <ATen/cuda/CUDAGeneratorImpl.h>
#endif
#if USING_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#endif
#include "autil/EnvUtil.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorMetrics.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/GrammarLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/MultiSeqLogitsProcessor.h"
#include "rtp_llm/cpp/utils/LinearBlocksUtil.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"

using namespace std;

namespace rtp_llm {
namespace {

constexpr size_t kSmallBeamSearchV1MaxBeamWidth = 8;  // Keep in sync with trt_beam_search kMaxBeamWidthForV1.

constexpr int64_t kInitialLogprobsHistoryCapacity = 64;

std::optional<std::string> validateOutputVocabRequest(GenerateConfig& config, size_t output_vocab_size) {
    if (config.repetition_penalty != 1.0f || config.presence_penalty != 0.0f || config.frequency_penalty != 0.0f) {
        return "output vocabulary pruning does not support active repetition, presence, or frequency penalties";
    }
    if (config.no_repeat_ngram_size.value_or(0) > 0) {
        return "output vocabulary pruning does not support no_repeat_ngram_size";
    }
    if (config.in_think_mode) {
        return "output vocabulary pruning does not support think mode";
    }
    if (config.return_logits || config.return_prompt_logits || config.return_all_probs != ReturnAllProbsMode::NONE
        || config.calculate_loss != 0 || !config.select_tokens_id.empty() || !config.select_tokens_str.empty()) {
        return "output vocabulary pruning does not support full-vocabulary logits, probabilities, labels, or loss";
    }
    if (config.hasNumBeams()) {
        const size_t max_num_beams = static_cast<size_t>(config.maxNumBeams());
        if (output_vocab_size < max_num_beams) {
            return "output vocabulary size must be at least the maximum beam width";
        }
        if (config.variable_num_beams.empty() && max_num_beams <= kSmallBeamSearchV1MaxBeamWidth
            && output_vocab_size <= 2 * max_num_beams) {
            return "output vocabulary size must be greater than twice the maximum beam width for small-beam search";
        }
    }
    return std::nullopt;
}

bool useStreamAsyncReserveTokens() {
    return autil::EnvUtil::getEnv("RTP_LLM_STREAM_ASYNC", false);
}

}  // namespace

bool GenerateStream::requiresFullContextForHiddenStateCapture() const {
    const auto  role   = stream_cache_resource_->resourceContext().role_type;
    const auto& config = *generateConfig();
    return (role == RoleType::PREFILL || role == RoleType::PDFUSION)
           && (config.isPrefillOnly() || (config.capture_hidden_states && !config.reuse_cache));
}

bool GenerateStream::isHiddenStateCaptureCandidate() const {
    return !hasError() && hasFullContextCaptureGeometry();
}

bool GenerateStream::canExecuteReservedHiddenStateCapture() const {
    // After scheduling, RPC reportError changes the response, not the reservation or its packed rows.
    return hasHiddenStateCaptureReservation() && hasFullContextCaptureGeometry();
}

bool GenerateStream::hasFullContextCaptureGeometry() const {
    const auto& config = *generateConfig();
    return requiresFullContextForHiddenStateCapture() && !(config.capture_hidden_states && config.reuse_cache)
           && !chunkedPrefillEnabled() && !isFakeStream() && !generate_input_->fake_query
           && isContextStream() && !hasNumBeams() && maxBatchSize() == 1 && currentBatchSize() == 1 && iterCount() == 0
           && inputLength() > 0 && seqLength() == inputLength() && reuseLength() == 0;
}

bool GenerateStream::hasHiddenStateCaptureReservation() const {
    return hidden_state_capture_reservation_ && hidden_state_capture_reservation_->active();
}

void GenerateStream::setHiddenStateCaptureReservation(HiddenStateCaptureReservationPtr reservation, bool owns_admission) {
    if (owns_admission && reservation && reservation->active() && generateConfig()->max_new_tokens > 0
        && requiresFullContextForHiddenStateCapture()) {
        bypass_cache_for_admitted_capture_ = true;
    }
    hidden_state_capture_reservation_ = std::move(reservation);
}

void GenerateStream::cancelHiddenStateCapture() const {
    if (hidden_state_capture_reservation_) {
        hidden_state_capture_reservation_->cancel();
    }
}

GenerateStream::GenerateStream(const shared_ptr<GenerateInput>& input,
                               const ModelConfig&               model_config,
                               const RuntimeConfig&             runtime_config,
                               const ResourceContext&           resource_context,
                               kmonitor::MetricsReporterPtr     metrics_reporter,
                               size_t                           extra_reserve_token_num,
                               bool                             perf_test):
    generate_input_(input),
    max_seq_len_(model_config.max_seq_len),
    vocab_size_(model_config.vocab_size),
    output_vocab_size_(model_config.output_vocab_ids.size()),
    stream_cache_resource_(std::make_shared<StreamCacheResource>(
        this, resource_context, input->need_release_resource, input->generate_config->adapter_name)),
    need_release_resource_(input->need_release_resource),
    gen_timeline_(input->generate_config->gen_timeline),
    metrics_reporter_(metrics_reporter),
    special_tokens_(model_config.special_tokens),
    mutex_(std::make_shared<std::mutex>()),
    consumer_cv_(std::make_shared<std::condition_variable>()),
    mm_position_ids_style_(PositionIdsStyle(model_config.mm_model_config.mm_position_ids_style)),
    dtype_(model_config.data_type),
    hidden_size_(model_config.hidden_size) {
    RTP_LLM_PROFILE_FUNCTION();
    request_profile_.begin(input->request_id, input->begin_time_us, input->generate_config->global_request_id);
    stream_async_reserve_ = useStreamAsyncReserveTokens();
    generate_input_->generate_config->validateLogprobs();
    generate_input_->generate_config->validatePrefillOnly();
    if (!updatePrefix(resource_context.system_prompt)) {
        return;
    }

    // batch size depends on perf_test_, initialize it first
    perf_test_ = perf_test || autil::EnvUtil::getEnv("PERF_TEST", false);
    RTP_LLM_CHECK_WITH_INFO(!generate_input_->generate_config->return_logprobs
                                || (!generate_input_->generate_config->hasNumBeams()
                                    && generate_input_->generate_config->num_return_sequences <= 1),
                            "return_logprobs does not support beam search or num_return_sequences > 1");
    logprobs_content_started_->store(!generate_input_->generate_config->in_think_mode, std::memory_order_relaxed);
    if (perf_test_ && hasNumBeams()) {
        // TODO(zhangjianning.zjn): support perf test for beam search
        RTP_LLM_LOG_WARNING("beam search does not support PERF_TEST for now");
    }

    // Note it is invalid to use currentBatchSize here, because currentBatchSize depends on complete_token_ids_,
    // which has not been initialized yet
    const size_t init_batch_size = batchSize(0);

    begin_time_us_ = input->begin_time_us;
    if (generate_input_->generate_config->calculate_loss && inputLength() > 1) {
        loss_ = torch::zeros({(int64_t)inputLength() - 1}, torch::kFloat32);
    }
    if (generate_input_->generate_config->return_all_hidden_states) {
        setReturnLastHiddenStates(true);
    }
    complete_token_ids_ = std::make_shared<CompleteTokenIds>(
        init_batch_size, maxBatchSize(), max_seq_len_, model_config.attn_config.tokens_per_block);
    complete_token_ids_->init(input, extra_reserve_token_num);

    last_output_pos_                 = seqLength();
    last_frontend_metric_output_pos_ = last_output_pos_;

    sampling_state_.cum_log_probs = torch::zeros({(int64_t)init_batch_size}, torch::kFloat32);

    is_context_stream_ = std::make_shared<std::atomic<bool>>(true);
    generate_status_   = std::make_shared<GenerateStateMachine>(stream_cache_resource_);
    sub_generate_status_.reserve(maxBatchSize());
    sub_generate_status_.clear();
    resizeSubGenerateStatus(init_batch_size);

    stream_cache_resource_->init(init_batch_size);

    setReturnAllProbs(generate_input_->generate_config->return_all_probs);

    // Chunked requests remain valid serving work, but are not capture candidates.
    const auto chunk_size = runtime_config.fifo_scheduler_config.prefill_chunk_size;
    if (!input->fake_query && chunk_size > 0
        && (resource_context.role_type == RoleType::PREFILL || resource_context.role_type == RoleType::PDFUSION)) {
        const auto& config = *generateConfig();
        const char* reason = isGroup()                                       ? "force_batch" :
                             hasNumBeams()                                   ? "num_beams" :
                             returnLogits()                                  ? "return_logits" :
                             returnPromptLogits()                            ? "return_prompt_logits" :
                             calculateLoss()                                 ? "calculate_loss" :
                             config.return_hidden_states                     ? "return_hidden_states" :
                             config.return_all_hidden_states                 ? "return_all_hidden_states" :
                             getReturnAllProbs() != ReturnAllProbsMode::NONE ? "return_all_probs" :
                             input->custom_output_token_position >= 0        ? "custom_output" :
                             multimodalFeaturesLength() != 0                 ? "multimodal" :
                                                                               nullptr;
        if (reason != nullptr) {
            reportEvent(
                StreamEvents::Error, ErrorCode::INVALID_PARAMS, "chunked prefill incompatible: " + std::string(reason));
            return;
        }
        setChunkSize(static_cast<int>(chunk_size));
    }

    int64_t processor_eos_token_id = special_tokens_.eos_token_id;
    if (output_vocab_size_ > 0) {
        const auto& output_vocab_ids = model_config.output_vocab_ids;
        const auto  eos_it =
            std::lower_bound(output_vocab_ids.begin(), output_vocab_ids.end(), special_tokens_.eos_token_id);
        if (eos_it == output_vocab_ids.end() || *eos_it != special_tokens_.eos_token_id) {
            reportError(ErrorCode::INVALID_PARAMS, "primary EOS token is absent from the configured output vocabulary");
            return;
        }
        processor_eos_token_id = std::distance(output_vocab_ids.begin(), eos_it);

        if (auto error = validateOutputVocabRequest(*generateConfig(), output_vocab_size_)) {
            reportError(ErrorCode::INVALID_PARAMS, *error);
            return;
        }
    }

    auto processors_result = LogitsProcessorFactory::createLogitsProcessors(generate_input_,
                                                                            init_batch_size,
                                                                            maxBatchSize(),
                                                                            processor_eos_token_id,
                                                                            nullptr,
                                                                            !resource_context.defer_grammar_to_pp_tail,
                                                                            output_vocab_size_ > 0, streamLogTag());
    if (processors_result.ok()) {
        auto processors                   = std::move(processors_result.value());
        sampling_state_.logits_processors = std::move(processors);
    } else {
        const auto& err = processors_result.status();
        reportEventWithoutLock(StreamEvents::Error, err.code(), err.ToString());
    }

    if (calculateSoftmaxProbs()) {
        sampling_state_.softmax_probs =
            torch::zeros({(int64_t)maxBatchSize(), (int64_t)maxTokenNum()}, torch::kFloat32);
    }

    if (generateConfig()->random_seed.has_value()) {
#if defined(USING_CUDA) || defined(USING_ROCM)
        sampling_state_.generator = torch::make_generator<torch::CUDAGeneratorImpl>();
#else
        sampling_state_.generator = torch::make_generator<torch::CPUGeneratorImpl>();
#endif
        sampling_state_.generator.set_current_seed(generateConfig()->random_seed.value());
    }
}

void GenerateStream::resetBeginTime(int64_t begin_time_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    begin_time_us_                     = begin_time_us;
    wait_time_us_                      = 0;
    scheduler_enqueue_time_us_         = 0;
    can_run_time_us_                   = 0;
    kv_ready_time_us_                  = 0;
    prefill_previous_release_us_       = 0;
    prefill_previous_release_recorded_ = false;
    loading_cache_start_time_us_       = 0;
    loading_cache_done_time_us_        = 0;
    first_running_time_us_             = 0;
    prefill_dispatch_time_us_          = 0;
    prefill_forward_time_us_           = 0;
    cache_exposed_wait_start_us_       = 0;
    cache_exposed_wait_us_             = 0;
    loading_cache_latency_us_          = 0;
    load_done_to_running_us_           = 0;
    loading_cache_succeeded_           = false;
    if (running_started_) {
        running_started_time_us_ = begin_time_us;
    }
}

bool GenerateStream::hasCacheKeys() const {
    return stream_cache_resource_->hasCacheKeys();
}

const CacheKeysType& GenerateStream::cacheKeys(int32_t batch_id) const {
    return stream_cache_resource_->cacheKeys(batch_id);
}

absl::Status GenerateStream::initKVBlock() {
    RTP_LLM_PROFILE_FUNCTION();
    std::lock_guard<std::mutex> lock(*mutex_);
    if (generate_status_->status == StreamState::WAITING) {
        recordWaitLatency();
    }
    auto ret = stream_cache_resource_->initKVBlock();
    if (!ret.ok()) {
        RTP_LLM_LOG_WARNING("GenerateStream::initKVBlock: initKVBlock failed, stream_id: %lld", streamId());
    }
    return ret;
}

void GenerateStream::fakeInitKVBlock(size_t reserved_blocks, BlockIdxType block_id) {
    std::lock_guard<std::mutex> lock(*mutex_);
    stream_cache_resource_->fakeInitKVBlock(reserved_blocks, block_id);
}

absl::Status GenerateStream::incrKVBlock() {
    RTP_LLM_PROFILE_FUNCTION();
    std::lock_guard<std::mutex> lock(*mutex_);
    return stream_cache_resource_->incrKVBlock();
}

void GenerateStream::setKVCacheWriteProgress(uint64_t step, const std::shared_ptr<torch::Event>& event) {
    std::lock_guard<std::mutex> lock(*mutex_);
    stream_cache_resource_->setKVCacheWriteProgress(step, event);
}

void GenerateStream::releaseResource() {
    RTP_LLM_PROFILE_FUNCTION();
    // Return KV blocks only after all workers that captured this stream finish.
    // Earlier release could let a worker write into blocks owned by another stream.
    waitPendingAsyncBookkeeping();
    cancelHiddenStateCapture();
    std::lock_guard<std::mutex> lock(*mutex_);
    if (!stream_cache_resource_->isResourceReleased()) {
        stream_cache_resource_->releaseResource();
    }
}

void GenerateStream::onLocalCleanupProgress(std::function<void()> callback) {
    {
        std::lock_guard<std::mutex> lock(cleanup_observers_mutex_);
        cleanup_observers_.push_back(callback);
    }
    callback();
}

void GenerateStream::notifyLocalCleanupProgress() {
    std::vector<std::function<void()>> callbacks;
    {
        std::lock_guard<std::mutex> lock(cleanup_observers_mutex_);
        callbacks = cleanup_observers_;
    }
    for (const auto& callback : callbacks) {
        callback();
    }
}

bool GenerateStream::hasPendingLocalCleanup() const {
    if (!isFinished() || isDeferredReleasePending() || hasPendingAsyncBookkeeping()) {
        return true;
    }
    std::lock_guard<std::mutex> lock(*mutex_);
    const auto&                 resource = *stream_cache_resource_;
    return (resource.resourceContext().cache_manager && !resource.isResourceReleased()) || resource.p2pReleasePending();
}

void GenerateStream::incPendingAsyncBookkeeping() {
    async_bookkeeping_->count.fetch_add(1, std::memory_order_acq_rel);
}

void GenerateStream::decPendingAsyncBookkeepingAndMaybeRelease() {
    int prev = async_bookkeeping_->count.fetch_sub(1, std::memory_order_acq_rel);
    RTP_LLM_CHECK(prev >= 1);
    if (prev == 1) {
        {
            std::lock_guard<std::mutex> lk(async_bookkeeping_->mu);
        }
        async_bookkeeping_->cv.notify_all();
        // The last worker performs any deferred release after its update lock
        // has unwound, so releaseResource() can safely re-enter mutex_.
        if (async_bookkeeping_->defer_release.exchange(false, std::memory_order_acq_rel)) {
            releaseResource();
        }
        if (isFinished()) {
            notifyLocalCleanupProgress();
        }
    }
}

bool GenerateStream::hasPendingAsyncBookkeeping() const {
    return async_bookkeeping_->count.load(std::memory_order_acquire) > 0;
}

void GenerateStream::waitPendingAsyncBookkeeping() {
    std::unique_lock<std::mutex> lk(async_bookkeeping_->mu);
    async_bookkeeping_->cv.wait(lk, [this] { return async_bookkeeping_->count.load(std::memory_order_acquire) == 0; });
}

void GenerateStream::markDeferredRelease() {
    async_bookkeeping_->defer_release.store(true, std::memory_order_release);
}

bool GenerateStream::deferResourceReleaseIfBusy() {
    // The last worker takes this same mutex before observing defer_release.
    std::lock_guard<std::mutex> lock(async_bookkeeping_->mu);
    if (!hasPendingAsyncBookkeeping()) {
        return false;
    }
    markDeferredRelease();
    return true;
}

bool GenerateStream::isDeferredReleasePending() const {
    return async_bookkeeping_->defer_release.load(std::memory_order_acquire);
}
void GenerateStream::setNeedReleaseResource(bool need_release_resource) {
    need_release_resource_ = need_release_resource;
    stream_cache_resource_->setNeedReleaseResource(need_release_resource);
}
int GenerateStream::nextNeedBlockNums(int reserve_step) const {
    // TODO: maybe need fix when context and reuse
    return stream_cache_resource_->singleBatchNeedBlocks(seqLength(), reserve_step) * nextBatchSize();
}

int GenerateStream::estimateKVNeedBlocks(int                remaining_tokens,
                                         int                target_batch_size,
                                         const std::string& pool_tag) const {
    const int reserve_step   = complete_token_ids_->getReserveStep();
    int       common_seq_len = std::min(complete_token_ids_->commonSeqLength(), seqLength());
    if (target_batch_size > 1) {
        common_seq_len = common_seq_len / seqSizePerBlock() * seqSizePerBlock();
    }
    return stream_cache_resource_->estimatePeakNeedBlocks(
        seqLength(), common_seq_len, remaining_tokens, reserve_step, target_batch_size, pool_tag);
}

int GenerateStream::estimateInitialNeedBlocks(const std::string& pool_tag) const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return estimateKVNeedBlocks(/*remaining_tokens=*/0, currentBatchSize(), pool_tag);
}

int GenerateStream::estimatePeakNeedBlocks(int remaining_tokens, const std::string& pool_tag) const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return estimateKVNeedBlocks(remaining_tokens, maxBatchSize(), pool_tag);
}

void GenerateStream::drainLinearHistoryForAdmission() {
    const auto& manager = stream_cache_resource_->resourceContext().cache_manager;
    if (!manager || !manager->cacheConfig().enable_linear_cache_reclaim) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(*mutex_);
        if (!stream_cache_resource_->canReclaimLinearHistory(maxBatchSize()) || isContextStream()
            || stream_cache_resource_->curBlocksNum() == 0) {
            return;
        }
    }
    // update/specUpdate acquire mutex_ before publishing their committed
    // watermark. Joining while holding it would deadlock the output worker.
    waitPendingAsyncBookkeeping();
    std::lock_guard<std::mutex> lock(*mutex_);
    stream_cache_resource_->drainLinearHistory();
}

std::shared_ptr<GenerateInput> GenerateStream::generateInput() const {
    return generate_input_;
}
std::shared_ptr<GenerateConfig>& GenerateStream::generateConfig() const {
    return generate_input_->generate_config;
}
bool GenerateStream::isStreaming() const {
    if (generate_input_->generate_config->hasNumBeams()) {
        return false;
    }
    return generate_input_->generate_config->is_streaming;
}

int64_t GenerateStream::streamId() const {
    return generate_input_->request_id;
}

std::string GenerateStream::streamLogTag() const {
    const auto& request_info = generate_input_->request_info;
    std::string tag          = std::string("request_id=") + std::to_string(streamId()) + " trace_id=" + traceId();
    if (!request_info.request_id.empty()) {
        tag += " source_request_id=" + request_info.request_id;
    }
    if (!request_info.frontend_ip.empty()) {
        tag += " frontend_ip=" + request_info.frontend_ip;
    }
    if (!request_info.dash_ip.empty()) {
        tag += " dash_ip=" + request_info.dash_ip;
    }
    if (!request_info.source_role.empty()) {
        tag += " source_role=" + request_info.source_role;
    }
    return tag;
}

std::string GenerateStream::adapterName() const {
    return generate_input_->generate_config->adapter_name;
}

rtp_llm::SpecialTokens GenerateStream::specialTokens() const {
    return special_tokens_;
}

int GenerateStream::batchSize(int output_len) const {
    if (generate_input_->generate_config->hasNumBeams()) {
        return numBeams(output_len);
    } else {
        return std::max(numReturnSequences(), 1);
    }
}

int GenerateStream::currentBatchSize() const {
    return batchSize(outputTokenLen());
}

int GenerateStream::nextBatchSize() const {
    return batchSize(outputTokenLen() + 1);
}

int GenerateStream::maxBatchSize() const {
    if (generate_input_->generate_config->hasNumBeams()) {
        return maxNumBeams();
    } else {
        return std::max(numReturnSequences(), 1);
    };
}

int GenerateStream::numBeams(int output_length) const {
    if (output_length == 0) {
        // num_beams should be 1 for the first step
        return 1;
    }

    int var_steps = generate_input_->generate_config->variable_num_beams.size();
    if (var_steps == 0) {
        return generate_input_->generate_config->num_beams;
    } else {
        int idx = output_length < var_steps ? output_length - 1 : var_steps - 1;
        return generate_input_->generate_config->variable_num_beams[idx];
    }
}

int GenerateStream::currentNumBeams() const {
    return numBeams(outputTokenLen());
}

int GenerateStream::nextNumBeams() const {
    return numBeams(outputTokenLen() + 1);
}

int GenerateStream::maxNumBeams() const {
    return generate_input_->generate_config->maxNumBeams();
}

bool GenerateStream::hasNumBeams() const {
    return generate_input_->generate_config->hasNumBeams();
}

bool GenerateStream::usesBeamSearchTokenLayoutForCurrentStep() const {
    return currentNumBeams() > 1 || nextNumBeams() > 1;
}

bool GenerateStream::needTilingForSampling() const {
    return isContextStream() && currentBatchSize() != nextBatchSize() && !hasNumBeams();
}

int GenerateStream::numReturnSequences() const {
    return generate_input_->generate_config->num_return_sequences;
}

bool GenerateStream::calculateLoss() const {
    return loss_.defined() && loss_index_ < inputLength() - 1;
}

bool GenerateStream::calculateSoftmaxProbs() const {
    return generate_input_->generate_config->return_softmax_probs;
}

bool GenerateStream::returnLogits() const {
    return generate_input_->generate_config->return_logits;
}

bool GenerateStream::returnPromptLogits() const {
    return generate_input_->generate_config->return_prompt_logits;
}

bool GenerateStream::returnCumLogProbs() const {
    return generate_input_->generate_config->return_cum_log_probs;
}

bool GenerateStream::genTimeline() const {
    return genTimelineAtSeqLength(seqLength());
}

bool GenerateStream::genTimelineAtSeqLength(int seq_length) const {
    return seq_length <= inputLength() + profileStep() - 1 ? gen_timeline_ : false;
}

void GenerateStream::setGenTimeline(bool gen_timeline) {
    gen_timeline_ = gen_timeline;
}

int GenerateStream::profileStep() const {
    return generate_input_->generate_config->profile_step;
}

bool GenerateStream::updatePrefix(const std::shared_ptr<SystemPrompt>& system_prompt) {
    if (system_prompt) {
        auto prefix_param = system_prompt->getPromptParams(*generate_input_->generate_config);
        if (!prefix_param.prompt_tokens.empty()) {
            auto total_input_len = inputLength() + prefix_param.prompt_tokens.size();
            if (total_input_len >= max_seq_len_) {
                reportEvent(StreamEvents::Error,
                            ErrorCode::LONG_PROMPT_ERROR,
                            "after update prefix, total input len " + std::to_string(total_input_len)
                                + " is greater than max seq len " + std::to_string(max_seq_len_));
                return false;
            }
            generate_input_->updatePrefix(prefix_param.prompt_tokens);
        }
    }
    return true;
}

size_t GenerateStream::maxSeqLen() const {
    return max_seq_len_;
}

int GenerateStream::inputLength() const {
    return generate_input_->inputLength();
}

int GenerateStream::seqLength() const {
    return complete_token_ids_->seqLength();
}

int GenerateStream::seqSizePerBlock() const {
    return stream_cache_resource_->seqSizePerBlock();
}

int GenerateStream::contextLength() const {
    if (useChunkWindow()) {
        return currentChunkLen();
    }
    int begin_pos = prefixLength();
    int end_pos   = seqLength();
    return end_pos - begin_pos;
}

int GenerateStream::prefixLength() const {
    return reuse_length_;
}

int GenerateStream::reuseLength() const {
    return reuse_length_;
}

// ---- chunked prefill ----
bool GenerateStream::useChunkWindow() const {
    // Enable chunk windows after cache reuse is finalized or explicitly for warmup.
    return chunkedPrefillEnabled() && (getStatus() == StreamState::RUNNING || warmup_chunk_window_)
           && isContextStream();
}

int GenerateStream::currentChunkLen() const {
    int remaining = seqLength() - reuse_length_;
    if (!chunkedPrefillEnabled() || chunk_size_ >= remaining) {
        return remaining;  // not chunking / last chunk: take all that's left
    }
    return chunk_size_;
}

bool GenerateStream::isLastChunk() const {
    return reuse_length_ + currentChunkLen() >= seqLength();
}

bool GenerateStream::isMiddleChunk() const {
    // a context chunk that is NOT the final one → produces no sampled token / no output row
    return useChunkWindow() && !isLastChunk();
}

bool GenerateStream::hasPendingChunk() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return useChunkWindow() && reuseLength() < seqLength();
}

void GenerateStream::advanceChunk() {
    reuse_length_ += currentChunkLen();
    chunk_advanced_ = true;
}

int GenerateStream::nextChunkBoundaryToken() const {
    // Absolute position right after the current chunk window. A middle chunk never reaches
    // seqLength(), so boundary_pos is always a valid prompt-token index here.
    const int boundary_pos = prefixLength() + contextLength();
    return complete_token_ids_->contextTokens(0, boundary_pos, 1).at(0);
}

int GenerateStream::initialReuseLength() const {
    return __atomic_load_n(&initial_reuse_length_, __ATOMIC_RELAXED);
}

void GenerateStream::setReuseLength(int reuse_length) {
    reuse_length_ = reuse_length;
}

void GenerateStream::setLocalReuseLength(int length) {
    local_reuse_length_ = length;
    setDeviceReuseLength(std::max(local_reuse_length_ - host_reuse_length_ - disk_reuse_length_, 0));
}

void GenerateStream::setRemoteReuseLength(int length) {
    remote_reuse_length_ = length;
}

int GenerateStream::localReuseLength() const {
    return local_reuse_length_;
}

void GenerateStream::setDeviceReuseLength(int length) {
    device_reuse_length_ = length;
}

int GenerateStream::deviceReuseLength() const {
    return device_reuse_length_;
}

int GenerateStream::remoteReuseLength() const {
    return remote_reuse_length_;
}

void GenerateStream::setHostReuseLength(int length) {
    host_reuse_length_ = length;
    setDeviceReuseLength(std::max(local_reuse_length_ - host_reuse_length_ - disk_reuse_length_, 0));
}

int GenerateStream::hostReuseLength() const {
    return host_reuse_length_;
}

void GenerateStream::setDiskReuseLength(int length) {
    disk_reuse_length_ = length;
    setDeviceReuseLength(std::max(local_reuse_length_ - host_reuse_length_ - disk_reuse_length_, 0));
}

int GenerateStream::diskReuseLength() const {
    return disk_reuse_length_;
}

void GenerateStream::setInitialReuseLength(int initial_reuse_length) {
    // NOTE: no upper-bound check against seqLength() here. Under CP sharding the
    // connector reuse lengths are accounted in canonical block tokens
    // (seq_size_per_block * cp_size), which can legitimately exceed the
    // rank-local sequence length.
    __atomic_store_n(&initial_reuse_length_, initial_reuse_length, __ATOMIC_RELAXED);
}

void GenerateStream::setWritebackFirstUseLength(int length) {
    writeback_first_use_length_ = length;
}

int GenerateStream::writebackFirstUseLength() const {
    return writeback_first_use_length_;
}

int GenerateStream::prefillWritebackFirstUseLength() const {
    return prefill_writeback_first_use_length_;
}

void GenerateStream::setPrefillReuseLength(int64_t total,
                                           int64_t local,
                                           int64_t remote,
                                           int64_t memory,
                                           int64_t disk,
                                           bool    independent_pools,
                                           int     writeback_first_use_len) {
    prefill_writeback_first_use_length_ = writeback_first_use_len;
    prefill_independent_block_pools_ = independent_pools;
    prefill_total_reuse_len_         = total;
    prefill_local_reuse_len_         = local;
    prefill_remote_reuse_len_        = remote;
    prefill_memory_reuse_len_        = memory;
    prefill_disk_reuse_len_          = disk;
}

bool GenerateStream::prefillUsesIndependentBlockPools() const {
    return prefill_independent_block_pools_;
}

int64_t GenerateStream::prefillTotalReuseLen() const {
    return prefill_total_reuse_len_;
}

int64_t GenerateStream::prefillLocalReuseLen() const {
    return prefill_local_reuse_len_;
}

int64_t GenerateStream::prefillRemoteReuseLen() const {
    return prefill_remote_reuse_len_;
}

int64_t GenerateStream::prefillMemoryReuseLen() const {
    return prefill_memory_reuse_len_;
}

int64_t GenerateStream::prefillDiskReuseLen() const {
    return prefill_disk_reuse_len_;
}

void GenerateStream::incLastOutputPos() {
    last_output_pos_++;
    last_frontend_metric_output_pos_++;
}

bool GenerateStream::isContextStream() const {
    return is_context_stream_->load(std::memory_order_acquire);
}

const torch::Tensor& GenerateStream::cumLogProbs() const {
    return sampling_state_.cum_log_probs;
}

torch::Tensor GenerateStream::completeTokenIds() {
    return complete_token_ids_->completeTokenIds();
}

std::vector<int> GenerateStream::completeTokenIdsVec(int batch_idx) {
    RTP_LLM_CHECK(batch_idx < currentBatchSize());
    return complete_token_ids_->completeTokenIdsVec(batch_idx);
}




int GenerateStream::currentExecuteTokenSize() {
    return currentExecuteTokens(0).size() * currentBatchSize();
}

std::vector<torch::Tensor> GenerateStream::multimodalFeatures() const {
    if (generate_input_->multimodal_features) {
        return generate_input_->multimodal_features.value();
    } else {
        return std::vector<torch::Tensor>();
    }
}

std::vector<torch::Tensor> GenerateStream::multimodalExtraInput() const {
    if (generate_input_->mm_extra_input) {
        return generate_input_->mm_extra_input.value();
    }
    return std::vector<torch::Tensor>();
}

bool GenerateStream::hasMultimodalExtraInput() const {
    if (generate_input_->mm_extra_input) {
        return generate_input_->mm_extra_input.value().size() > 0;
    }
    return false;
}

int GenerateStream::multimodalFeaturesLength() const {
    if (generate_input_->multimodal_features) {
        return generate_input_->multimodal_features.value().size() * currentBatchSize();
    } else {
        return 0;
    }
}

torch::Tensor GenerateStream::multimodalLocations() const {
    if (!generate_input_->mm_locs) {
        return torch::Tensor();
    }
    return generate_input_->mm_locs.value();
}

vector<int> GenerateStream::textTokensMask() const {
    if (!generate_input_->text_tokens_mask) {
        return {};
    }
    auto& mask  = generate_input_->text_tokens_mask.value();
    auto* data  = mask.data_ptr<int>();
    int   start = reuseLength() > 0 ? reuseLength() : 0;
    return vector<int>(data + start, data + mask.numel());
}

torch::Tensor GenerateStream::generateContextPositionIds() {
    // Cache prompt-derived position ids; chunked prefill reuses them across chunks.
    if (!context_position_ids_) {
        context_position_ids_ = PositionIdsGenerator::generatePositionIds(generate_input_->inputLength(),
                                                                          mm_position_ids_style_,
                                                                          generate_input_->mm_locs,
                                                                          generate_input_->mm_position_ids);
    }
    return context_position_ids_.value();
}

int32_t GenerateStream::generateNextPositionId(int32_t* now_pos, std::optional<int32_t> sequence_length) {
    // Do not use value_or(seqLength()) here: value_or eagerly evaluates its
    // argument and would reintroduce a racy read for device-authoritative MTP.
    const int32_t effective_sequence_length = sequence_length.has_value() ? sequence_length.value() : seqLength();
    if (isMiddleChunk()) {
        const auto position_ids           = generateContextPositionIds();
        const auto position_id_len_factor = mm_position_ids_style_ == PositionIdsStyle::MROPE ? 3 : 1;
        const auto boundary_pos           = prefixLength() + contextLength();
        std::memcpy(now_pos,
                    position_ids.data_ptr<int32_t>() + boundary_pos * position_id_len_factor,
                    position_id_len_factor * sizeof(int32_t));
        return boundary_pos;
    }

    if (!context_position_ids_) {
        const int32_t anchor = effective_sequence_length - 1;
        const int32_t width  = mm_position_ids_style_ == PositionIdsStyle::MROPE ? 3 : 1;
        std::fill_n(now_pos, width, anchor);
        return anchor;
    }
    PositionIdsGenerator::generateNextPositionId(
        now_pos, effective_sequence_length, mm_position_ids_style_, context_position_ids_.value());
    return effective_sequence_length - 1;
}

vector<int> GenerateStream::currentExecuteTokens(int batch_idx) const {
    // TODO(xinfei.sxf) 在query部分回退，重运行case下，这个不对
    if (isContextStream()) {
        return complete_token_ids_->contextTokens(batch_idx, prefixLength(), contextLength());
    } else {
        return complete_token_ids_->currentExecuteTokens(batch_idx);
    }
}

void GenerateStream::step() {
    // iter_count represents the times of the stream participates in running
    iter_count_++;
}

void GenerateStream::spStep() {
    sp_iter_count_++;
}

void GenerateStream::addFrontendContextExecuteMetrics(int64_t execute_time_us,
                                                      int64_t context_token_num,
                                                      int64_t context_token_num_with_cache) {
    if (execute_time_us <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(*mutex_);
    if (context_token_num > 0) {
        frontend_context_token_num_ += context_token_num;
        frontend_context_execute_time_us_ += execute_time_us;
    }
    if (context_token_num_with_cache > 0) {
        frontend_context_token_num_with_cache_ += context_token_num_with_cache;
        frontend_context_execute_time_with_cache_us_ += execute_time_us;
    }
}

void GenerateStream::addFrontendGenerateExecuteMetrics(int64_t execute_time_us, int64_t generate_token_num) {
    if (generate_token_num > 0) {
        std::lock_guard<std::mutex> lock(*mutex_);
        frontend_generate_execute_time_us_ += std::max<int64_t>(execute_time_us, 0);
        frontend_generate_token_num_ += generate_token_num;
    }
}

void GenerateStream::mergePrefillFrontendContextMetrics(int64_t tokens,
                                                        int64_t tokens_with_cache,
                                                        int64_t execute_us,
                                                        int64_t execute_with_cache_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    mergePrefillFrontendContextMetricsWithoutLock(tokens, tokens_with_cache, execute_us, execute_with_cache_us);
}

void GenerateStream::mergePrefillFrontendContextMetricsWithoutLock(int64_t tokens,
                                                                   int64_t tokens_with_cache,
                                                                   int64_t execute_us,
                                                                   int64_t execute_with_cache_us) {
    frontend_context_token_num_ += tokens;
    frontend_context_token_num_with_cache_ += tokens_with_cache;
    frontend_context_execute_time_us_ += execute_us;
    frontend_context_execute_time_with_cache_us_ += execute_with_cache_us;
}

int64_t GenerateStream::frontendContextTokenNum() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return frontend_context_token_num_;
}

int64_t GenerateStream::frontendContextTokenNumWithCache() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return frontend_context_token_num_with_cache_;
}

int64_t GenerateStream::frontendContextExecuteTimeUs() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return frontend_context_execute_time_us_;
}

int64_t GenerateStream::frontendContextExecuteTimeWithCacheUs() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return frontend_context_execute_time_with_cache_us_;
}

int64_t GenerateStream::getTimeoutMs() const {
    return generate_input_->generate_config->timeout_ms;
}

bool GenerateStream::checkTimeoutAndHasError() {
    std::lock_guard<std::mutex> lock(*mutex_);
    checkTimeoutWithoutLock();
    return hasErrorWithoutLock();
}

void GenerateStream::checkTimeoutWithoutLock() {
    // Consumer-visible events and timeout publication share mutex_. Once a
    // consumer-ready event has linearized, a later scheduler timeout must not
    // replace it with the higher-precedence timeout error.
    // A completed response may still be waiting for its final metrics sample.
    // That bookkeeping must not turn successful generation into a timeout.
    if (consumerReadyWithoutLock() || consumerFinishedWithoutLock()) {
        return;
    }

    auto       running_time_ms = (autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_) / 1000;
    auto       timeout_ms      = getTimeoutMs();
    const bool timed_out       = generate_input_->request_deadline_ms > 0 ?
                                     autil::TimeUtility::currentTimeInMicroSeconds() / 1000 >= deadlineMs() :
                                     timeout_ms > 0 && timeout_ms < running_time_ms;
    if (timed_out) {
        reportTimeoutWithoutLock(running_time_ms, timeout_ms);
    }
}

void GenerateStream::recordWaitLatency() {
    wait_time_us_ = autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_;
}

void GenerateStream::recordSchedulerEnqueueTime(int64_t time_us) {
    if (scheduler_enqueue_time_us_ == 0) {
        scheduler_enqueue_time_us_ = time_us;
        auto& recorder             = ExecutionRecorder::instance();
        if (!isFakeStream() && recorder.enabled()) {
            recorded_request_ = std::make_shared<RecordedRequest>(recorder);
        }
    }
}

void GenerateStream::recordCanRunTime() {
    if (can_run_time_us_ == 0) {
        can_run_time_us_ = autil::TimeUtility::currentTimeInMicroSeconds();
    }
}

void GenerateStream::recordLoadingCacheStartTime() {
    if (loading_cache_start_time_us_ == 0) {
        loading_cache_start_time_us_ = autil::TimeUtility::currentTimeInMicroSeconds();
    }
}

void GenerateStream::recordLoadingCacheDoneTime() {
    const auto now_us = autil::TimeUtility::currentTimeInMicroSeconds();
    if (cache_exposed_wait_start_us_ > 0) {
        cache_exposed_wait_us_ += std::max<int64_t>(0, now_us - cache_exposed_wait_start_us_);
        cache_exposed_wait_start_us_ = 0;
    }
    if (loading_cache_done_time_us_ == 0) {
        loading_cache_done_time_us_ = now_us;
        loading_cache_succeeded_    = !hasErrorWithoutLock();
        if (loading_cache_start_time_us_ > 0) {
            loading_cache_latency_us_ = now_us - loading_cache_start_time_us_;
        }
    }
}

void GenerateStream::recordKvReadyTime(int64_t time_us) {
    if (kv_ready_time_us_ == 0 && time_us >= can_run_time_us_) {
        kv_ready_time_us_ = time_us;
    }
}

void GenerateStream::recordRunningTime() {
    if (first_running_time_us_ != 0) {
        return;
    }
    first_running_time_us_ = autil::TimeUtility::currentTimeInMicroSeconds();
    if (loading_cache_done_time_us_ > 0) {
        load_done_to_running_us_ = first_running_time_us_ - loading_cache_done_time_us_;
    }
}

void GenerateStream::recordPrefillDispatchTime(int64_t time_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    if (prefill_dispatch_time_us_ == 0) {
        prefill_dispatch_time_us_ = time_us;
    }
}

void GenerateStream::recordPrefillPreviousReleaseTime(int64_t time_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    if (!prefill_previous_release_recorded_) {
        prefill_previous_release_us_       = time_us;
        prefill_previous_release_recorded_ = true;
    }
}

void GenerateStream::recordPrefillForwardTime(int64_t time_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    if (prefill_forward_time_us_ == 0) {
        prefill_forward_time_us_ = time_us;
    }
}

void GenerateStream::startCacheExposedWait(int64_t time_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    // FIFO calls this only for the current LOADING_CACHE attempt; an earlier
    // retry may already have set the first-completion timestamp.
    if (cache_exposed_wait_start_us_ == 0 && loading_cache_start_time_us_ > 0) {
        cache_exposed_wait_start_us_ = time_us;
    }
}

void GenerateStream::endCacheExposedWait(int64_t time_us) {
    std::lock_guard<std::mutex> lock(*mutex_);
    endCacheExposedWaitWithoutLock(time_us);
}

void GenerateStream::endCacheExposedWaitWithoutLock(int64_t time_us) {
    if (cache_exposed_wait_start_us_ > 0) {
        cache_exposed_wait_us_ += std::max<int64_t>(0, time_us - cache_exposed_wait_start_us_);
        cache_exposed_wait_start_us_ = 0;
    }
}

void GenerateStream::reportTimeoutWithoutLock(int64_t running_time_ms, int64_t timeout_ms) {
    reportEventWithoutLock(StreamEvents::Error,
                           ErrorCode::GENERATE_TIMEOUT,
                           "query has been running " + std::to_string(running_time_ms) + " ms, "
                               + "timeout_ms = " + std::to_string(timeout_ms) + ", it's timeout");
}

bool GenerateStream::reportUpdateErrorWithoutLock(const std::optional<ErrorInfo>& error_info) {
    if (!error_info.has_value() || !error_info->hasError()) {
        return false;
    }
    const auto& error = error_info.value();
    reportEventWithoutLock(StreamEvents::Error, error.code(), error.ToString());
    return true;
}

bool GenerateStream::prepareUpdateWithoutLock(const std::optional<ErrorInfo>& error_info, bool force_update_info) {
    if (reportUpdateErrorWithoutLock(error_info)) {
        return false;
    }

    const bool middle_chunk = isMiddleChunk();
    // Forced terminal updates may publish output, but must not advance a chunk.
    if ((hasErrorWithoutLock() || isFinished()) && (!force_update_info || middle_chunk)) {
        return false;
    }
    if (middle_chunk) {
        advanceChunk();
        return false;
    }
    if (isContextStream()) {
        stream_cache_resource_->publishPrefillCache(seqLength());
    }
    is_context_stream_->store(false, std::memory_order_release);
    return true;
}

bool GenerateStream::hasEvent(StreamEvents::EventType event) const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return hasEventWithoutLock(event);
}

bool GenerateStream::hasEventWithoutLock(StreamEvents::EventType event) const {
    return generate_status_->hasEvent(event);
}

void GenerateStream::clearCanRun() {
    std::lock_guard<std::mutex> lock(*mutex_);
    generate_status_->clearCanRun();
}

StreamState GenerateStream::getStatus() const {
    return generate_status_->getStatus();
}

bool GenerateStream::isFinished() const {
    return getStatus() == StreamState::FINISHED;
}

bool GenerateStream::finishWithoutGenerate() {
    {
        std::lock_guard<std::mutex> lock(*mutex_);
        checkTimeoutWithoutLock();
        if (getStatus() != StreamState::WAITING) {
            return false;
        }
        // No token was generated here: do not publish GenerateDone or execution timing.
        generate_status_->status.store(StreamState::FINISHED, std::memory_order_release);
        consumer_cv_->notify_all();
    }
    releaseResource();
    notifyLocalCleanupProgress();
    reportMetricOnce();
    return true;
}

bool GenerateStream::isActive() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return !hasErrorWithoutLock() && getStatus() != StreamState::FINISHED;
}

bool GenerateStream::finishOrCancel(int64_t wait_timeout_ms, const std::string& cancel_reason) {
    RTP_LLM_CHECK_WITH_INFO(wait_timeout_ms >= 0, "finishOrCancel wait_timeout_ms must be non-negative");

    std::unique_lock<std::mutex> lock(*mutex_);
    const auto                   lifecycle_finished = [this] { return getStatus() == StreamState::FINISHED; };
    if (lifecycle_finished()) {
        return true;
    }

    const bool successful_completion_pending =
        hasEventWithoutLock(StreamEvents::GenerateDone) && !hasErrorWithoutLock();
    if (!successful_completion_pending) {
        reportEventWithoutLock(StreamEvents::Error, ErrorCode::CANCELLED, cancel_reason);
    }

    bool finished = false;
    if (wait_timeout_ms == 0) {
        consumer_cv_->wait(lock, lifecycle_finished);
        finished = true;
    } else {
        finished = consumer_cv_->wait_for(lock, std::chrono::milliseconds(wait_timeout_ms), lifecycle_finished);
    }

    if (!finished && !hasErrorWithoutLock()) {
        reportEventWithoutLock(StreamEvents::Error,
                               ErrorCode::CANCELLED,
                               cancel_reason + ": timed out waiting for scheduler lifecycle commit");
    }
    return finished;
}

void GenerateStream::setReserveStep(size_t reserve_step) {
    // Keep GenerateStream as the only entry point for setting reserve_step.
    reserve_step_ = reserve_step;
    generate_status_->setReserveStep(reserve_step);
    complete_token_ids_->setReserveStep(static_cast<int>(reserve_step));
}

StreamState GenerateStream::moveToNext(bool coalesce_mtp_lookahead) {
    // Grow capacity from the published bound without waiting for accepted
    // tokens. Any required join must remain outside mutex_: specUpdate uses it.
    // The error transition skips reservation and defers KV release to the last worker.
    if (!hasEvent(StreamEvents::Error) && !prepareMtpCacheForNextStep()) {
        waitPendingAsyncBookkeeping();
    }

    StreamState            state;
    bool                   should_report_metric = false;
    std::optional<int64_t> handoff_to_running_us;
    {
        std::lock_guard<std::mutex> lock(*mutex_);
        checkTimeoutWithoutLock();
        const auto old_status = getStatus();
        // Errors may arrive while several PP chunks still own this request's KV.
        if (isPPInflight()) {
            return old_status;
        }
        // Chunked context rounds must not take the decode-time KV growth path.
        if (old_status == StreamState::RUNNING && chunkedPrefillEnabled() && isContextStream()
            && !generate_status_->checkFinished()) {
            return old_status;
        }
        state                 = generate_status_->moveToNext(coalesce_mtp_lookahead);
        const auto new_status = getStatus();
        if (old_status == StreamState::LOADING_CACHE && new_status != StreamState::LOADING_CACHE
            && cache_exposed_wait_start_us_ > 0) {
            const auto now_us = autil::TimeUtility::currentTimeInMicroSeconds();
            cache_exposed_wait_us_ += std::max<int64_t>(0, now_us - cache_exposed_wait_start_us_);
            cache_exposed_wait_start_us_ = 0;
        }
        const char* phase    = new_status == StreamState::RUNNING       ? "running" :
                               new_status == StreamState::LOADING_CACHE ? "loading_cache" :
                                                                          "waiting";
        const char* terminal = new_status != StreamState::FINISHED                         ? nullptr :
                               generate_status_->error_info.ok()                           ? "finished" :
                               generate_status_->error_info.code() == ErrorCode::CANCELLED ? "cancelled" :
                                                                                             "error";
        request_profile_.observe(phase, terminal);

        if ((old_status == StreamState::WAITING && new_status != StreamState::WAITING)
            || (old_status != StreamState::RUNNING && new_status == StreamState::RUNNING && !running_started_)) {
            const auto transition_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
            if (old_status == StreamState::WAITING && new_status != StreamState::WAITING) {
                wait_time_us_ = transition_time_us - begin_time_us_;
            }
            if (old_status != StreamState::RUNNING && new_status == StreamState::RUNNING && !running_started_) {
                running_started_            = true;
                running_started_time_us_    = transition_time_us;
                const auto handoff_ready_us = p2pHandoffReadyTimeUs();
                if (handoff_ready_us > 0) {
                    handoff_to_running_us = transition_time_us - handoff_ready_us;
                }
            }
        }
        should_report_metric = old_status != StreamState::FINISHED && new_status == StreamState::FINISHED;

        if (new_status != old_status) {
            consumer_cv_->notify_all();
        }
    }
    if (handoff_to_running_us && metrics_reporter_) {
        P2PConnectorMetricsCollector collector;
        collector.decode_handoff_ready_to_running_us = *handoff_to_running_us;
        metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, &collector);
    }
    // Report terminal stream metrics outside the stream mutex; the reporter
    // may take its own locks and must not nest under mutex_.
    if (should_report_metric) {
        notifyLocalCleanupProgress();
        reportMetricOnce();
    }
    return state;
}

bool GenerateStream::prepareMtpCacheForNextStep() {
    if (getStatus() != StreamState::RUNNING || !hasPendingAsyncBookkeeping()) {
        return true;
    }

    std::lock_guard<std::mutex> lock(*mutex_);
    // Terminal streams need no next-step allocation. Let the state machine
    // defer resource release to the last worker instead of joining it here.
    if (!hasPendingAsyncBookkeeping() || generate_status_->checkFinished()) {
        return true;
    }
    const auto state = getMtpAsyncDeviceState();
    // Normal decode can reserve from its published next length while the host
    // commit is pending. Without device input there is no published length:
    // join before allocation reads seqLength(), otherwise a page crossing can
    // leave the next model input with the previous step's shorter block table.
    // MTP publishes its state before claiming the worker, so a nonzero epoch
    // distinguishes its page-table snapshot from normal decode.
    if (state.epoch == 0) {
        const auto normal_state = getNormalAsyncDeviceState();
        if (!stream_cache_resource_ || !stream_cache_resource_->canReclaimLinearHistory(maxBatchSize())) {
            return normal_state.next_real_seq_len > 0;
        }
        // A reclaiming stream may use existing blocks but must wait for the
        // host's retirement watermark before physically growing the table.
        return normal_state.epoch != 0 && normal_state.next_real_seq_len > 0
               && stream_cache_resource_->singleBatchNeedBlocks(normal_state.next_real_seq_len,
                                                                static_cast<int>(reserve_step_))
                      == 0;
    }
    if (canReserveMtpCacheWithoutBookkeepingJoin(state)) {
        // handleRunning owns the batched snapshot reservation/upload path.
        return true;
    }
    if (!hasMtpCacheSnapshot(state) || state.next_seq_len_upper_bound <= 0 || !stream_cache_resource_
        || maxBatchSize() != 1 || hasNumBeams() || mtpCacheSnapshotNeedsHostRegather()) {
        return false;
    }
    if (stream_cache_resource_->singleBatchNeedBlocks(state.next_seq_len_upper_bound, static_cast<int>(reserve_step_))
        == 0) {
        return true;
    }
    if (stream_cache_resource_->canReclaimLinearHistory(maxBatchSize())) {
        return false;
    }

    RTP_LLM_PROFILE_SCOPE("stream.reserve_mtp_cache_from_upper_bound");
    const auto& config = stream_cache_resource_->resourceContext().cache_manager->cacheConfig();
    if (config.linear_replay.enabled() && !stream_cache_resource_->linearReplayLease()) {
        return false;
    }
    const auto& tags     = config.groupTags();
    const auto& resource = stream_cache_resource_->kvCache();
    RTP_LLM_CHECK_WITH_INFO(state.next_kv_cache_block_id_gpu.size(0) == static_cast<int64_t>(tags.size()),
                            "MTP cache snapshot must match the allocator topology");
    // Only legacy LINEAR groups permute proposal slots. Preserve their device
    // prefix whether the worker has already committed its host swaps or not.
    std::vector<BlockIndicesType> previous_linear_blocks(tags.size());
    std::vector<size_t>           previous_kernel_sizes(tags.size(), 0);
    for (size_t row = 0; row < tags.size(); ++row) {
        if (config.isLegacyLinearGroup(static_cast<int>(row))) {
            previous_linear_blocks[row] = resource.blocks(0, tags[row]);
            previous_kernel_sizes[row]  = resource.kernelBlocks(0, tags[row]).size();
        }
    }
    if (!stream_cache_resource_->incrKVBlock(state.next_seq_len_upper_bound, /*preserve_inflight=*/true).ok()) {
        // The allocator rolls back partial additions. Let the ordinary path
        // retry/report the allocation failure after the worker has finished.
        return false;
    }
    for (size_t row = 0; row < tags.size(); ++row) {
        const auto& previous = previous_linear_blocks[row];
        const auto& current  = resource.blocks(0, tags[row]);
        if (current.size() < previous.size()
            || !std::equal(
                previous.begin(), previous.end(), current.begin(), [](BlockIdxType before, BlockIdxType after) {
                    // GC can clear slots behind the committed tail. Rebinding a
                    // live slot still requires authoritative host tables below.
                    return isNullBlockIdx(after) || before == after;
                })) {
            // Filling an old sparse slot must follow the same pending
            // permutation. Join and regather authoritative host tables rather
            // than replacing an already-advanced device prefix with host data.
            std::lock_guard<std::mutex> state_lock(*mtp_async_state_mutex_);
            if (mtp_async_state_.epoch == state.epoch) {
                mtp_cache_snapshot_needs_host_regather_ = true;
            }
            return false;
        }
    }

    const auto pinned_i32 = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    auto       rebuild    = [&](bool kernel) {
        int64_t width = 0;
        for (const auto& tag : tags) {
            const auto& blocks = kernel ? resource.kernelBlocks(0, tag) : resource.blocks(0, tag);
            width              = std::max(width, static_cast<int64_t>(blocks.size()));
        }
        auto host = torch::zeros({static_cast<int64_t>(tags.size()), 1, width}, pinned_i32);
        for (size_t row = 0; row < tags.size(); ++row) {
            const auto& blocks = kernel ? resource.kernelBlocks(0, tags[row]) : resource.blocks(0, tags[row]);
            std::copy(blocks.begin(), blocks.end(), host.data_ptr<int32_t>() + row * width);
        }
        const auto& previous = kernel ? state.next_kv_cache_kernel_block_id_gpu : state.next_kv_cache_block_id_gpu;
        // PyTorch's pinned allocator delays reuse until the copy completes.
        auto device = host.to(previous.options(), /*non_blocking=*/true);
        for (size_t row = 0; row < tags.size(); ++row) {
            const int64_t prefix = kernel ? previous_kernel_sizes[row] : previous_linear_blocks[row].size();
            if (prefix > 0) {
                device.select(0, row).narrow(1, 0, prefix).copy_(previous.select(0, row).narrow(1, 0, prefix));
            }
        }
        return device;
    };
    auto                        physical = rebuild(false);
    auto                        kernel   = rebuild(true);
    std::lock_guard<std::mutex> state_lock(*mtp_async_state_mutex_);
    RTP_LLM_CHECK_WITH_INFO(mtp_async_state_.epoch == state.epoch,
                            "MTP cache reservation raced another state publication");
    mtp_async_state_.next_kv_cache_block_id_gpu        = std::move(physical);
    mtp_async_state_.next_kv_cache_kernel_block_id_gpu = std::move(kernel);
    // The rebuilt GPU tables widened in place; drop the published batch so the
    // next round overlays the wider snapshot and broadcasts it to TP peers.
    mtp_async_state_.batch.reset();
    mtp_async_state_.batch_row = -1;
    return true;
}

bool GenerateStream::needsAsyncBookkeepingJoinForKvReservation() const {
    if (getStatus() != StreamState::RUNNING || !hasPendingAsyncBookkeeping()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(*mutex_);
    if (!hasPendingAsyncBookkeeping() || generate_status_->checkFinished()) {
        return false;
    }
    const auto state = getMtpAsyncDeviceState();
    if (state.epoch == 0) {
        const auto normal_state = getNormalAsyncDeviceState();
        if (!stream_cache_resource_ || !stream_cache_resource_->canReclaimLinearHistory(maxBatchSize())) {
            return normal_state.next_real_seq_len <= 0;
        }
        return !(normal_state.epoch != 0 && normal_state.next_real_seq_len > 0
                 && stream_cache_resource_->singleBatchNeedBlocks(
                        normal_state.next_real_seq_len, static_cast<int>(reserve_step_))
                        == 0);
    }
    if (!hasMtpCacheSnapshot(state) || state.next_seq_len_upper_bound <= 0 || !stream_cache_resource_
        || maxBatchSize() != 1 || hasNumBeams() || mtpCacheSnapshotNeedsHostRegather()) {
        return true;
    }
    if (canReserveMtpCacheWithoutBookkeepingJoin(state)) {
        return false;
    }
    if (stream_cache_resource_->singleBatchNeedBlocks(state.next_seq_len_upper_bound, static_cast<int>(reserve_step_))
        == 0) {
        return false;
    }
    // Non-reclaim streams with a live snapshot grow in place inside
    // prepareMtpCacheForNextStep() without joining the async worker.
    if (stream_cache_resource_->canReclaimLinearHistory(maxBatchSize())) {
        return true;
    }
    const auto& manager = stream_cache_resource_->resourceContext().cache_manager;
    if (manager && manager->cacheConfig().linear_replay.enabled() && !stream_cache_resource_->linearReplayLease()) {
        return true;
    }
    return false;
}

void GenerateStream::setPPInflight() {
    std::lock_guard<std::mutex> lock(*mutex_);
    pp_inflight_.fetch_add(1, std::memory_order_release);
}

void GenerateStream::clearPPInflight() {
    std::lock_guard<std::mutex> lock(*mutex_);
    const auto                  count = pp_inflight_.load(std::memory_order_acquire);
    RTP_LLM_CHECK_WITH_INFO(count > 0, "PP execution completed more than once, request_id=%ld", streamId());
    pp_inflight_.fetch_sub(1, std::memory_order_release);
}

bool GenerateStream::isPPInflight() const {
    return pp_inflight_.load(std::memory_order_acquire) != 0;
}

bool GenerateStream::needsProactiveMtpKvGrowth() const {
    if (getStatus() != StreamState::RUNNING || hasPendingAsyncBookkeeping() || isContextStream()
        || maxBatchSize() != 1 || hasNumBeams() || stream_cache_resource_ == nullptr || reserve_step_ <= 1) {
        return false;
    }
    std::lock_guard<std::mutex> lock(*mutex_);
    if (hasErrorWithoutLock() || generate_status_->checkFinished() || stream_cache_resource_->isResourceReleased()
        || !stream_cache_resource_->getKVBlockUpdateMapping().empty()) {
        return false;
    }
    const int64_t committed  = static_cast<int64_t>(seqLength());
    const int64_t reserve    = static_cast<int64_t>(reserve_step_);
    const int64_t next_round = committed + reserve;
    const int64_t max_useful = static_cast<int64_t>(maxTokenNum());
    if (next_round >= max_useful) {
        return false;
    }
    return stream_cache_resource_->singleBatchNeedBlocks(static_cast<int>(next_round), static_cast<int>(reserve)) > 0;
}

bool GenerateStream::proactiveGrowMtpKvBlock(bool coalesce_one_page) {
    if (getStatus() != StreamState::RUNNING || hasPendingAsyncBookkeeping() || isContextStream()
        || maxBatchSize() != 1 || hasNumBeams() || stream_cache_resource_ == nullptr || reserve_step_ <= 1) {
        return false;
    }
    std::lock_guard<std::mutex> lock(*mutex_);
    if (getStatus() != StreamState::RUNNING || hasPendingAsyncBookkeeping() || hasErrorWithoutLock()
        || generate_status_->checkFinished() || stream_cache_resource_->isResourceReleased()
        || !stream_cache_resource_->getKVBlockUpdateMapping().empty()) {
        return false;
    }
    const int64_t committed  = static_cast<int64_t>(seqLength());
    const int64_t reserve    = static_cast<int64_t>(reserve_step_);
    const int64_t block_sz   = static_cast<int64_t>(seqSizePerBlock());
    const int64_t next_round = committed + reserve;
    const int64_t max_useful = static_cast<int64_t>(maxTokenNum());
    if (block_sz <= 0 || next_round >= max_useful) {
        return false;
    }
    // Keep FULL and LINEAR groups growing together on one boundary, bounded by
    // one page above committed length (so LINEAR tail retention remains intact)
    // and clamped so we never allocate an extra page beyond maxTokenNum().
    const int64_t sync_target = committed + 2 * reserve;
    const int64_t upper_bound = max_useful > reserve ? (max_useful - reserve) : next_round;
    const int64_t desired     = coalesce_one_page ?
                                    std::max(next_round, std::min(committed + block_sz, upper_bound)) :
                                    std::max(next_round, std::min(sync_target, upper_bound));
    const int64_t target =
        std::min<int64_t>({desired, committed + block_sz, static_cast<int64_t>(maxSeqLen())});
    if (target <= committed) {
        return false;
    }
    const bool need_target =
        stream_cache_resource_->singleBatchNeedBlocks(static_cast<int>(target), static_cast<int>(reserve)) > 0;
    if (!need_target) {
        return false;
    }
    auto status = stream_cache_resource_->incrKVBlock(static_cast<int>(target));
    if (status.ok()) {
        return true;
    }
    // Under memory pressure, fall back to only the strictly required next-round
    // capacity; if that also fails, leave the stream untouched (non-fatal) so
    // the scheduler handles OOM/preemption on the next round.
    if (next_round < target
        && stream_cache_resource_->singleBatchNeedBlocks(static_cast<int>(next_round), static_cast<int>(reserve)) > 0) {
        status = stream_cache_resource_->incrKVBlock(static_cast<int>(next_round));
        return status.ok();
    }
    return false;
}

bool GenerateStream::canReserveMtpCacheWithoutBookkeepingJoin(const MtpAsyncDeviceState& state) const {
    if (!state.allow_async_cache_reservation || state.max_mtp_advance <= 0 || state.next_seq_len_upper_bound <= 0
        || !hasMtpCacheSnapshot(state) || !stream_cache_resource_ || maxBatchSize() != 1 || hasNumBeams()) {
        return false;
    }
    const auto& manager = stream_cache_resource_->resourceContext().cache_manager;
    if (!manager || (manager->cpSlotMapper() && manager->cpSlotMapper()->isSharded())) {
        return false;
    }
    for (const auto& group : manager->cacheConfig().topology().groups()) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            return false;
        }
        if (group.policy.group_type != CacheGroupType::SWA) {
            continue;
        }
        const int64_t block_tokens   = group.seqSizePerBlock();
        const int64_t retained_pages = std::max(1u, group.policy.active_tail_blocks) + reserve_step_;
        // pre-sampler joins the preceding host commit before another dispatch.
        // Thus the oldest unfinished KV consumer is at most two MTP advances
        // behind this bound. Account for window, forward reservation, and page
        // alignment; pruning beyond this retained tail cannot touch its pages.
        // A state-cache group without a declared window conservatively needs a
        // whole logical page. Keep the allocator's existing retention policy.
        const int64_t history_tokens =
            group.policy.sliding_window_size > 0 ? group.policy.sliding_window_size : block_tokens;
        if (block_tokens <= 0 || retained_pages < 2
            || (retained_pages - 1) * block_tokens < history_tokens + 2LL * state.max_mtp_advance + reserve_step_ + 2) {
            return false;
        }
    }
    return true;
}

bool GenerateStream::replaceMtpCacheSnapshot(uint64_t                   expected_epoch,
                                             torch::Tensor              physical,
                                             torch::Tensor              kernel,
                                             std::vector<torch::Tensor> host_buffers,
                                             bool                       upload_pending) {
    std::lock_guard<std::mutex> lock(*mtp_async_state_mutex_);
    if (mtp_async_state_.epoch != expected_epoch) {
        return false;
    }
    mtp_async_state_.next_kv_cache_block_id_gpu        = std::move(physical);
    mtp_async_state_.next_kv_cache_kernel_block_id_gpu = std::move(kernel);
    mtp_async_state_.cache_snapshot_host_buffers       = std::move(host_buffers);
    mtp_async_state_.cache_snapshot_upload_pending     = upload_pending;
    mtp_cache_snapshot_needs_host_regather_            = false;
    // Replacing or queueing a grown page-table snapshot invalidates the frozen
    // tables inside any published continuation batch; drop batch ownership so
    // the next round overlays the updated snapshot (matching prepareMtpCacheForNextStep).
    mtp_async_state_.batch.reset();
    mtp_async_state_.batch_row = -1;
    return true;
}

absl::Status GenerateStream::reserveMtpCacheFromUpperBound(const MtpAsyncDeviceState& state) {
    RTP_LLM_PROFILE_SCOPE("stream.reserve_mtp_cache_from_upper_bound");
    auto status = stream_cache_resource_->incrKVBlock(state.next_seq_len_upper_bound);
    if (!status.ok()) {
        return status;
    }
    const auto& resource       = stream_cache_resource_->kvCache();
    const auto& tags           = stream_cache_resource_->resourceContext().cache_manager->cacheConfig().groupTags();
    int64_t     physical_width = 0;
    int64_t     kernel_width   = 0;
    for (const auto& tag : tags) {
        physical_width = std::max(physical_width, static_cast<int64_t>(resource.blocks(0, tag).size()));
        kernel_width   = std::max(kernel_width, static_cast<int64_t>(resource.kernelBlocks(0, tag).size()));
    }
    const auto pinned_i32     = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    const auto group_count    = static_cast<int64_t>(tags.size());
    const auto physical_count = group_count * physical_width;
    // One immutable allocation and upload; the two views retain independent
    // widths and values (physical and kernel IDs need not be identical).
    auto host          = torch::zeros({physical_count + group_count * kernel_width}, pinned_i32);
    auto physical_host = host.narrow(0, 0, physical_count).view({group_count, 1, physical_width});
    auto kernel_host = host.narrow(0, physical_count, group_count * kernel_width).view({group_count, 1, kernel_width});
    for (size_t row = 0; row < tags.size(); ++row) {
        const auto& physical = resource.blocks(0, tags[row]);
        const auto& kernel   = resource.kernelBlocks(0, tags[row]);
        std::copy(physical.begin(), physical.end(), physical_host.data_ptr<int32_t>() + row * physical_width);
        std::copy(kernel.begin(), kernel.end(), kernel_host.data_ptr<int32_t>() + row * kernel_width);
    }
    // Both views own the shared storage through the published snapshot.
    torch::Tensor physical;
    torch::Tensor kernel;
    const bool    same_device =
        state.next_kv_cache_block_id_gpu.device() == state.next_kv_cache_kernel_block_id_gpu.device();
    if (state.batch_cache_snapshot_upload && same_device) {
        RTP_LLM_CHECK_WITH_INFO(replaceMtpCacheSnapshot(state.epoch,
                                                        state.next_kv_cache_block_id_gpu,
                                                        state.next_kv_cache_kernel_block_id_gpu,
                                                        {std::move(physical_host), std::move(kernel_host)},
                                                        /*upload_pending=*/true),
                                "MTP cache reservation raced another state publication");
        return absl::OkStatus();
    }
    if (same_device) {
        auto device = host.to(state.next_kv_cache_block_id_gpu.options(), /*non_blocking=*/true);
        physical    = device.narrow(0, 0, physical_count).view_as(physical_host);
        kernel      = device.narrow(0, physical_count, group_count * kernel_width).view_as(kernel_host);
    } else {
        physical = physical_host.to(state.next_kv_cache_block_id_gpu.options(), /*non_blocking=*/true);
        kernel   = kernel_host.to(state.next_kv_cache_kernel_block_id_gpu.options(), /*non_blocking=*/true);
    }
    RTP_LLM_CHECK_WITH_INFO(
        replaceMtpCacheSnapshot(
            state.epoch, std::move(physical), std::move(kernel), {std::move(physical_host), std::move(kernel_host)}),
        "MTP cache reservation raced another state publication");
    return absl::OkStatus();
}

void GenerateStream::flushMtpCacheSnapshotUploads(const std::list<std::shared_ptr<GenerateStream>>& streams,
                                                  std::optional<torch::Stream>                      upload_stream) {
    RTP_LLM_PROFILE_SCOPE("mtp.flush_cache_snapshot_uploads");
    (void)upload_stream;  // Non-CUDA builds keep the caller-stream copy.
    struct Upload {
        std::shared_ptr<GenerateStream> stream;
        MtpAsyncDeviceState             state;
    };
    std::map<int, std::vector<Upload>> batches;
    for (const auto& stream : streams) {
        auto state = stream->getMtpAsyncDeviceState();
        if (state.cache_snapshot_upload_pending) {
            RTP_LLM_CHECK_WITH_INFO(hasMtpCacheSnapshot(state) && state.cache_snapshot_host_buffers.size() == 2,
                                    "pending MTP snapshot requires a valid device pair and two host views");
            batches[state.next_kv_cache_block_id_gpu.get_device()].push_back({stream, std::move(state)});
        }
    }
    for (const auto& [device, batch] : batches) {
        (void)device;
        int64_t total = 0;
        for (const auto& upload : batch) {
            for (const auto& tensor : upload.state.cache_snapshot_host_buffers) {
                RTP_LLM_CHECK_WITH_INFO(tensor.device().is_cpu() && tensor.scalar_type() == torch::kInt32
                                            && tensor.dim() == 3 && tensor.is_contiguous(),
                                        "pending MTP snapshot must be contiguous host int32 [group,1,blocks]");
                total += tensor.numel();
            }
        }
        auto    host   = torch::empty({total}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        int64_t offset = 0;
        for (const auto& upload : batch) {
            for (const auto& tensor : upload.state.cache_snapshot_host_buffers) {
                if (tensor.numel()) {
                    std::memcpy(host.data_ptr<int32_t>() + offset,
                                tensor.data_ptr<int32_t>(),
                                tensor.numel() * sizeof(int32_t));
                }
                offset += tensor.numel();
            }
        }
        const auto    options = batch.front().state.next_kv_cache_block_id_gpu.options();
        torch::Tensor gpu;
#if USING_CUDA
        if (options.device().is_cuda() && upload_stream && upload_stream->device_type() == c10::DeviceType::CUDA
            && upload_stream->device_index() == device) {
            const c10::cuda::CUDAGuard device_guard(options.device());
            const auto                 current = c10::cuda::getCurrentCUDAStream(device);
            cudaStreamCaptureStatus    capture_status;
            C10_CUDA_CHECK(cudaStreamIsCapturing(current.stream(), &capture_status));
            const auto copy = c10::cuda::CUDAStream(*upload_stream);
            if (capture_status == cudaStreamCaptureStatusNone && copy != current) {
                at::cuda::CUDAEvent uploaded;
                {
                    const c10::cuda::CUDAStreamGuard stream_guard(copy);
                    gpu = host.to(options, /*non_blocking=*/true);
                    uploaded.record(copy);
                }
                // The immutable host snapshot has no dependency on the preceding
                // model round. Preserve caller-stream readiness before publishing.
                uploaded.block(current);
                c10::cuda::CUDACachingAllocator::recordStream(gpu.storage().data_ptr(), current);
            } else {
                gpu = host.to(options, /*non_blocking=*/true);
            }
        } else
#endif
        {
            gpu = host.to(options, /*non_blocking=*/true);
        }
        offset = 0;
        for (const auto& upload : batch) {
            const auto& physical = upload.state.cache_snapshot_host_buffers[0];
            const auto& kernel   = upload.state.cache_snapshot_host_buffers[1];
            const auto  count    = physical.numel() + kernel.numel();
            RTP_LLM_CHECK_WITH_INFO(
                upload.stream->replaceMtpCacheSnapshot(
                    upload.state.epoch,
                    gpu.narrow(0, offset, physical.numel()).view(physical.sizes()),
                    gpu.narrow(0, offset + physical.numel(), kernel.numel()).view(kernel.sizes()),
                    {host.narrow(0, offset, physical.numel()).view(physical.sizes()),
                     host.narrow(0, offset + physical.numel(), kernel.numel()).view(kernel.sizes())}),
                "batched MTP upload raced another state publication");
            offset += count;
        }
    }
}

bool GenerateStream::hasError() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return hasErrorWithoutLock();
}

bool GenerateStream::hasErrorWithoutLock() const {
    return generate_status_->error_info.hasError();
}

bool GenerateStream::isSubGenerateDoneWithoutLock(int batch_id) const {
    return getStatus() == StreamState::FINISHED || sub_generate_status_[batch_id] == StreamState::FINISHED;
}

FirstError::Snapshot GenerateStream::firstError() {
    return generate_status_->first_error.snapshot();
}

ErrorInfo GenerateStream::statusInfo() {
    std::lock_guard<std::mutex> lock(*mutex_);
    return statusInfoWithoutLock();
}

ErrorInfo GenerateStream::statusInfoWithoutLock() const {
    return generate_status_->error_info;
}

bool GenerateStream::consumerFinishedWithoutLock() const {
    // Consumer completion includes pending GenerateDone, but lifecycle commit and
    // resource release remain scheduler-owned through moveToNext().
    return hasEventWithoutLock(StreamEvents::PrefillHandoffReady) || generate_status_->checkFinished();
}

bool GenerateStream::consumerReadyWithoutLock() const {
    return hasErrorWithoutLock() || consumerFinishedWithoutLock();
}

std::string GenerateStream::stopReason() {
    std::lock_guard<std::mutex> lock(*mutex_);
    return statusInfoWithoutLock().ToString();
}

size_t GenerateStream::iterCount() const {
    return iter_count_;
}

size_t GenerateStream::spIterCount() const {
    return sp_iter_count_;
}

void GenerateStream::setSpIterCount(int sp_iter_count) {
    sp_iter_count_ = sp_iter_count;
}

void GenerateStream::setKVCache(const BatchKVCacheResource& kv_cache_resource) {
    stream_cache_resource_->setKVCache(kv_cache_resource);
}

const BatchKVCacheResource& GenerateStream::kvCache() const {
    return stream_cache_resource_->kvCache();
}

BatchKVCacheResource& GenerateStream::kvCacheMutable() {
    return stream_cache_resource_->kvCacheMutable();
}

BatchKVCacheResourcePtr GenerateStream::kvCachePtr() {
    // TODO: set deleter if use BatchKVCacheResource to manager life cycles of kv cache automatically
    return std::shared_ptr<BatchKVCacheResource>(&stream_cache_resource_->kvCacheMutable(),
                                                 [](BatchKVCacheResource*) {});
}

const ResourceContext& GenerateStream::resourceContext() const {
    return stream_cache_resource_->resourceContext();
}

size_t GenerateStream::curBlocksNum() const {
    return stream_cache_resource_->curBlocksNum();
}

size_t GenerateStream::maxTokenNum() const {
    const int64_t request_limit = static_cast<int64_t>(generateConfig()->max_new_tokens) + inputLength();

    return std::min<int64_t>(max_seq_len_, request_limit);
}

size_t GenerateStream::nextStepSeqLengthLimit() const {
    int64_t reserve_tokens = static_cast<int64_t>(reserveStep());
    if (sp_output_buffer_) {
        int64_t sp_reserve_tokens = static_cast<int64_t>(sp_output_buffer_->propose_step);
        if (stream_async_reserve_) {
            sp_reserve_tokens = sp_reserve_tokens * 2 + 1;
        }
        reserve_tokens = std::max(reserve_tokens, sp_reserve_tokens);
    }

    const int64_t max_token_num_by_seq_len  = max_seq_len_ > reserve_tokens ? max_seq_len_ - reserve_tokens : 0;
    const int64_t max_token_num_by_generate = static_cast<int64_t>(generateConfig()->max_new_tokens) + inputLength();
    return std::min(max_token_num_by_seq_len, max_token_num_by_generate);
}

bool GenerateStream::needFinish() {
    const bool length_finished = seqLength() >= nextStepSeqLengthLimit();
    /** Check EOS/stop words even at the length limit so trailing tokens are still trimmed. */
    const bool tokens_finished = needFinishBySPTokens();
    return length_finished || tokens_finished;
}

bool GenerateStream::needFinishBySPTokens() {
    if (hasNumBeams()) {
        // update sub_generate_status to RUNNING for beam search,
        // as the same batch_id may refers to different beams between steps
        fillSubGenerateStatus(StreamState::RUNNING);
    }

    if (seqLength() >= generate_input_->generate_config->min_new_tokens + inputLength()) {
        matchEosToken();
        matchStopWordsList();
    }

    // check if all batch finished
    return std::all_of(sub_generate_status_.begin(), sub_generate_status_.end(), [](StreamState state) {
        return state == StreamState::FINISHED;
    });
}

void GenerateStream::matchEosToken() {
    for (int i = 0; i < currentBatchSize(); ++i) {
        matchEosToken(i);
    }
}

void GenerateStream::matchEosToken(int batch_id) {
    if ((!generate_input_->generate_config->ignore_eos)
        && complete_token_ids_->matchEosToken(batch_id, special_tokens_.eos_token_id)) {
        markSubGenerateFinished(batch_id);
    }
}

std::vector<int> GenerateStream::getLatestTokens(size_t token_num) {
    return complete_token_ids_->getLatestTokens(token_num);
}

void GenerateStream::matchStopWordsList() {
    if (seqLength() == inputLength()) {
        return;
    }
    for (int i = 0; i < currentBatchSize(); ++i) {
        matchStopWordsList(i);
    }
}

void GenerateStream::matchStopWordsList(int batch_id) {
    RTP_LLM_PROFILE_FUNCTION();
    // note: stop_words_list in generate_config contains stop_words_list in special_tokens
    bool match = false;
    for (auto& stop_words : generate_input_->generate_config->stop_words_list) {
        if (generate_input_->generate_config->ignore_eos && stop_words.size() == 1
            && stop_words[0] == special_tokens_.eos_token_id) {
            continue;
        }
        if (complete_token_ids_->matchStopWordsList(batch_id, stop_words)) {
            match = true;
            break;
        }
    }
    if (match) {
        markSubGenerateFinished(batch_id);
    }
}

void GenerateStream::specUpdate(const StreamSpecUpdateInfo& update_info,
                                bool                        update_processor,
                                RecordedTokenTiming*        timings,
                                size_t                      timing_count) {
    // Worker-thread MTP bookkeeping updates tokens/output and finish checks
    // before the next async dispatch. The speculative propose_step+1 window
    // already covers stop/EOS/max-token boundaries.
    RTP_LLM_PROFILE_FUNCTION();
    std::lock_guard<std::mutex> lock(*mutex_);
    const int                   old_seq_length = seqLength();
    RTP_LLM_LOG_DEBUG("stream [%s] spec update", streamLogTag().c_str());
    if (!prepareUpdateWithoutLock(update_info.error_info, update_info.force_update_info)) {
        return;
    }

    auto new_tokens = update_info.new_tokens;

    if (isPerfTest()) {
        const_cast<torch::Tensor&>(new_tokens).zero_();
    }

    auto      num_new_tokens = update_info.num_new_tokens;
    int       cur_cached_len = seqLength() - 1;

    int error_token_id = 0;
    if (!complete_token_ids_->update(new_tokens,
                                     begin_time_us_,
                                     num_new_tokens,
                                     generate_input_->inputLength(),
                                     maxTokenNum(),
                                     vocab_size_,
                                     hasNumBeams(),
                                     streamId(),
                                     error_token_id)) {
        reportErrorWithoutLock(ErrorCode::OUT_OF_VOCAB_RANGE,
                               "output token id:" + std::to_string(error_token_id)
                                   + " out of vocab size: " + std::to_string(vocab_size_));
        return;
    }
    num_new_tokens = std::max(0, seqLength() - old_seq_length);

    int nxt_cached_len   = seqLength() - 1;
    int accept_token_num = nxt_cached_len - cur_cached_len;

    // Speculative verify rows: backfill the pre-verify cached length and the
    // accepted token count while holding the stream lock. Guarded by
    // speculative_propose_step so prefill updates (always zero) never
    // overwrite the gather-sourced kv_len of prefill rows. Early returns
    // above leave both null: omitted means unknown, not zero.
    if (timings && timing_count && update_info.speculative_propose_step > 0) {
        for (size_t i = 0; i < timing_count; ++i) {
            timings[i].kv_len     = cur_cached_len;
            timings[i].accept_len = accept_token_num;
        }
    }

    // The stream token history is authoritative. Advance every processor exactly
    // once before mutating speculative buffers, cache layout or published output.
    if (update_processor) {
        if (auto error = updateLogitProcessorStatus(new_tokens, accept_token_num); error.has_value()) {
            reportEventWithoutLock(StreamEvents::Error, error->code(), error->ToString());
            return;
        }
    }

    if (update_info.speculative_propose_step > 0) {
        sp_iter_count_++;
        speculative_proposed_draft_tokens_ += update_info.speculative_propose_step;
        // Match the A/R publication point exactly: stale/error updates above
        // contribute neither numerator nor denominator. Unknown is sticky.
        if (speculative_verified_draft_tokens_ >= 0) {
            const auto verified = update_info.verified_draft_tokens;
            if (verified < 0 || verified > update_info.speculative_propose_step
                || speculative_verified_draft_tokens_ > std::numeric_limits<int64_t>::max() - verified) {
                speculative_verified_draft_tokens_ = -1;
            } else {
                speculative_verified_draft_tokens_ += verified;
            }
        }
        speculative_accepted_tokens_per_pos_.resize(update_info.speculative_propose_step, 0);
        const int accepted_draft_tokens =
            std::clamp(update_info.accepted_draft_tokens, 0, update_info.speculative_propose_step);
        for (int position = 0; position < accepted_draft_tokens; ++position) {
            speculative_accepted_tokens_per_pos_[position]++;
        }
    }

    if (num_new_tokens > 0) {
    // update speculative output buffer
    const auto draft_count = update_info.draft_tokens.defined() ? update_info.draft_tokens.numel() : 0;
    RTP_LLM_CHECK_WITH_INFO(sp_output_buffer_ && sp_output_buffer_->tokens.defined()
                                && sp_output_buffer_->tokens.numel() >= draft_count + 1,
                            "speculative token buffer must contain target and draft slots");
    int  target_last_token = new_tokens.data_ptr<int>()[num_new_tokens - 1];
    int* spec_tokens       = sp_output_buffer_->tokens.data_ptr<int>();
    spec_tokens[0]         = target_last_token;
    if (draft_count > 0) {
        sp_output_buffer_->tokens.flatten().narrow(0, 1, draft_count).copy_(update_info.draft_tokens);
        propose_token_.assign(spec_tokens, spec_tokens + draft_count + 1);
    } else {
        // The legacy CPU side channel has no proposal. This covers both
        // commit-only steps and GPU-only fast paths, so GPU proposal lifetime
        // is controlled independently by draft_token_gpu below.
        propose_token_.clear();
    }

    sp_output_buffer_->hidden_states = update_info.draft_hidden_states;
    sp_output_buffer_->all_probs     = update_info.draft_token_probs;
    // Apply the explicit tri-state proposal update. PD partial updates use
    // nullopt to preserve the handoff proposal; GPU/CPU proposal producers use
    // a defined/undefined Tensor respectively to replace or clear the mirror.
    if (update_info.draft_token_gpu.has_value()) {
        sp_output_buffer_->propose_tokens_gpu = *update_info.draft_token_gpu;
    }

    // for spec-decode linear attention, we need to adjust cache blocks
    if (accept_token_num > 1 && stream_cache_resource_) {
        const auto& config   = stream_cache_resource_->resourceContext().cache_manager->cacheConfig();
        const auto& topology = config.topology();
        for (const auto& group : topology.groups()) {
            const int group_id = static_cast<int>(topology.groupIdForTag(group.tag));
            // Replay commits accepted state through its log, without proposal-slot swaps.
            if (!config.isLegacyLinearGroup(group_id)) {
                continue;
            }
            // Calculate the two swaps in this LINEAR group's block-table coordinates.
            const auto span = group.seqSizePerBlock();
            RTP_LLM_CHECK_WITH_INFO(span > 0 && span <= static_cast<size_t>(std::numeric_limits<int>::max()),
                                    "invalid LINEAR group %s token span %zu",
                                    group.tag.c_str(),
                                    span);
            const auto [cached_src, cached_dst] =
                getCachedTokenBlockSwapIdx(cur_cached_len, nxt_cached_len, static_cast<int>(span));
            const auto [final_src, final_dst] =
                getFinalTokenBlockSwapIdx(cur_cached_len, nxt_cached_len, static_cast<int>(span));
            const auto block_num  = stream_cache_resource_->kvCacheMutable().blocks(0, group.tag).size();
            const auto valid_swap = [block_num](int src, int dst) {
                return src == dst
                       || (src >= 0 && dst >= 0 && static_cast<size_t>(src) < block_num
                           && static_cast<size_t>(dst) < block_num);
            };
            RTP_LLM_CHECK_WITH_INFO(valid_swap(cached_src, cached_dst) && valid_swap(final_src, final_dst),
                                    "LINEAR group %s span %zu table size %zu cannot commit %d -> %d: "
                                    "swaps (%d,%d), (%d,%d)",
                                    group.tag.c_str(),
                                    span,
                                    block_num,
                                    cur_cached_len,
                                    nxt_cached_len,
                                    cached_src,
                                    cached_dst,
                                    final_src,
                                    final_dst);
            if (cached_src != cached_dst) {
                stream_cache_resource_->kvCacheMutable().swapBlocks(0, group.tag, cached_src, cached_dst);
            }
            if (final_src != final_dst) {
                stream_cache_resource_->kvCacheMutable().swapBlocks(0, group.tag, final_src, final_dst);
            }

            RTP_LLM_LOG_DEBUG("[stream %s (%d -> %d)] group %s swap cache blocks: %d -> %d, %d -> %d",
                              streamLogTag().c_str(),
                              cur_cached_len + 1,
                              nxt_cached_len + 1,
                              group.tag.c_str(),
                              cached_src,
                              cached_dst,
                              final_src,
                              final_dst);
        }
    } else {
        RTP_LLM_LOG_DEBUG("[stream %s (%d -> %d)] no swap cache blocks",
                          streamLogTag().c_str(),
                          cur_cached_len + 1,
                          nxt_cached_len + 1);
    }
    }

    // update normal output buffer
    updateLogprobsContentStarted(old_seq_length);
    if (update_info.token_logprobs.defined()) {
        const int32_t committed_tokens = std::max<int32_t>(seqLength() - old_seq_length, 0);
        const int32_t offset           = std::min<int32_t>(update_info.logprobs_offset, committed_tokens);
        const int32_t count            = committed_tokens - offset;
        if (count > 0) {
            setLogProbs(update_info.token_logprobs.narrow(1, 0, count),
                        update_info.top_logprob_token_ids.narrow(1, 0, count),
                        update_info.top_logprobs.narrow(1, 0, count),
                        torch::Tensor(),
                        old_seq_length + offset);
        }
    }
    // Prefill publishes the first token's probabilities from this update to Decode.
    updateOutput({.new_tokens             = new_tokens,
                  .num_new_tokens         = num_new_tokens,
                  .update_remote_generate = update_info.update_remote_generate,
                  .force_update_info      = update_info.force_update_info,
                  .token_logprobs         = update_info.token_logprobs,
                  .top_logprob_token_ids  = update_info.top_logprob_token_ids,
                  .top_logprobs           = update_info.top_logprobs,
                  .logprobs_offset        = update_info.logprobs_offset});
    // Accepted tokens and both speculative cache swaps are now committed.
    // The scheduler will reclaim history before its next allocation.
    stream_cache_resource_->reclaimLinearHistory(nxt_cached_len);
    // Freeze TTFT after output update while holding the stream lock; mirrors
    // update(). Later speculative steps re-freeze the same first-token value.
    if (timings && timing_count && seqLength() > inputLength()) {
        for (size_t i = 0; i < timing_count; ++i) {
            timings[i].ttft_us = complete_token_ids_->firstTokenLatencyUs();
        }
    }
    if (update_info.kv_ready_token_count >= 0) {
        writeback_kv_ready_token_count_ = std::min(update_info.kv_ready_token_count, seqLength() - 1);
    }
}

absl::StatusOr<GenerateStream::LinearReplayRound> GenerateStream::prepareLinearReplayRound() {
    std::lock_guard<std::mutex> stream_lock(*mutex_);
    std::lock_guard<std::mutex> state_lock(*mtp_async_state_mutex_);
    auto&                       replay = stream_cache_resource_->linear_replay_;
    const auto&                 lease  = replay.lease;
    // Cancellation after batch admission does not invalidate this round's resources.
    // Keep its row and ownership until GPU use completes; output publication drops
    // errored streams, and the scheduler releases them after bookkeeping drains.
    if (!lease || stream_cache_resource_->isResourceReleased()) {
        return absl::FailedPreconditionError("target LINEAR replay requires a live log lease");
    }
    LinearReplayRound round;
    round.lease = lease;
    if (replay.window && replay.window->lease == lease) {
        round.previous_window = replay.window;
    }
    round.state_block_hold   = stream_cache_resource_->holdLinearReplayBlocks();
    round.initial_block_ids  = replay.initial_block_ids;
    round.initial_state_hold = replay.initial_state_hold;
    return round;
}

void GenerateStream::publishLinearReplayWindow(std::shared_ptr<const LinearReplayWindow> window) {
    std::lock_guard<std::mutex> stream_lock(*mutex_);
    std::lock_guard<std::mutex> state_lock(*mtp_async_state_mutex_);
    if (stream_cache_resource_->isResourceReleased() || isFinished() || hasErrorWithoutLock()) {
        return;
    }
    auto& replay = stream_cache_resource_->linear_replay_;
    // The executor publishes in step order, before launching async bookkeeping.
    if (window && window->lease == replay.lease) {
        replay.window = std::move(window);
        replay.clearInitialState();
    }
}

std::shared_ptr<LinearReplayBlockHold> GenerateStream::linearReplayStateBlockHold() const {
    std::lock_guard<std::mutex> lock(*mtp_async_state_mutex_);
    const auto&                 window = stream_cache_resource_->linear_replay_.window;
    return window ? window->state_block_hold : nullptr;
}

void GenerateStream::clearLinearReplayWindow() {
    std::lock_guard<std::mutex> lock(*mtp_async_state_mutex_);
    stream_cache_resource_->linear_replay_.window.reset();
}

void GenerateStream::update(const StreamUpdateInfo& update_info,
                            bool                    update_processor,
                            RecordedTokenTiming*    timings,
                            size_t                  timing_count) {
    RTP_LLM_PROFILE_FUNCTION();
    std::lock_guard<std::mutex> lock(*mutex_);
    updateWithoutLock(update_info, update_processor, timings, timing_count);
}

void GenerateStream::updateWithoutLock(const StreamUpdateInfo& update_info,
                                       bool                    update_processor,
                                       RecordedTokenTiming*    timings,
                                       size_t                  timing_count) {
    RTP_LLM_LOG_DEBUG("stream [%s] update", streamLogTag().c_str());
    if (!prepareUpdateWithoutLock(update_info.error_info, update_info.force_update_info)) {
        return;
    }

    const int   old_seq_length      = seqLength();
    const auto& new_tokens          = update_info.new_tokens;
    auto        num_new_tokens      = update_info.num_new_tokens;
    const bool  prefill_only_update = num_new_tokens == 0 && generate_input_->generate_config->isPrefillOnly();

    if (prefill_only_update && generate_status_->checkFinished() && !update_info.force_update_info) {
        return;
    }

    if (prefill_only_update) {
        RTP_LLM_CHECK(new_tokens.dim() == 2);
        RTP_LLM_CHECK(new_tokens.size(0) == currentBatchSize());
        RTP_LLM_CHECK(new_tokens.size(1) == 0);
    } else {
        int error_token_id = 0;
        if (!complete_token_ids_->update(new_tokens,
                                         begin_time_us_,
                                         num_new_tokens,
                                         generate_input_->inputLength(),
                                         maxTokenNum(),
                                         vocab_size_,
                                         usesBeamSearchTokenLayoutForCurrentStep(),
                                         streamId(),
                                         error_token_id)) {
            reportEventWithoutLock(StreamEvents::Error,
                                   ErrorCode::OUT_OF_VOCAB_RANGE,
                                   "output token id:" + std::to_string(error_token_id)
                                       + " out of vocab size: " + std::to_string(vocab_size_));
            return;
        }
    }

    resizeSubGenerateStatus(update_info.new_tokens.size(0));

    if (update_processor) {
        if (auto error = updateNormalLogitProcessorStatus(update_info); error.has_value()) {
            reportEventWithoutLock(StreamEvents::Error, error->code(), error->ToString());
            return;
        }
    }

    // TODO(xinfei.sxf) fix this (update_queue)
    updateLogprobsContentStarted(old_seq_length);
    if (update_info.token_logprobs.defined()) {
        const int32_t committed_tokens = std::max<int32_t>(seqLength() - old_seq_length, 0);
        const int32_t offset           = std::min<int32_t>(update_info.logprobs_offset, committed_tokens);
        const int32_t count            = committed_tokens - offset;
        if (count > 0) {
            setLogProbs(update_info.token_logprobs.narrow(1, 0, count),
                        update_info.top_logprob_token_ids.narrow(1, 0, count),
                        update_info.top_logprobs.narrow(1, 0, count),
                        update_info.src_batch_indices,
                        old_seq_length + offset);
        }
    }
    updateOutput(update_info);
    if (update_info.kv_ready_token_count >= 0) {
        writeback_kv_ready_token_count_ = std::min(update_info.kv_ready_token_count, seqLength() - 1);
    }

    // Freeze TTFT after output trimming while holding the stream lock.
    if (timings && seqLength() > inputLength()) {
        for (size_t i = 0; i < timing_count; ++i) {
            timings[i].ttft_us = complete_token_ids_->firstTokenLatencyUs();
        }
    }

    // checkFinished() 已将本轮 updateOutput 中上报的 GenerateDone/Error 事件应用到状态上，
    // 即使 moveToNext() 还未被调度器轮询，这里也能拿到与事件一致的"已完成"判断。
    bool is_done = generate_status_->checkFinished();

    if (!is_done || stream_cache_resource_->reuseCache()) {
        // kv cache blocks must be updated if REUSE_CACHE is on, even the stream is done
        auto update_res = updateKvCacheBlocks(update_info.src_batch_indices);
        if (!update_res) {
            reportErrorWithoutLock(ErrorCode::MALLOC_FAILED, "update kv cache blocks failed");
            return;
        }
    }
    // The sampled final token has not been executed yet. Publish only the
    // completed KV prefix, after any batch/cache-layout update succeeds.
    stream_cache_resource_->reclaimLinearHistory(seqLength() - 1);
}

// src_batch_indices: [batch_size] int, the element must less than the batch_size of last step.
bool GenerateStream::updateKvCacheBlocks(const torch::Tensor& src_batch_indices) {
    RTP_LLM_PROFILE_FUNCTION();
    if (!src_batch_indices.defined() || src_batch_indices.numel() == 0) {
        // no need to update, clear update mapping
        stream_cache_resource_->clearKVBlockUpdateMapping();
        return true;
    }

    auto*            data = src_batch_indices.data_ptr<int32_t>();
    std::vector<int> block_src_batch(data, data + src_batch_indices.numel());
    RTP_LLM_CHECK(block_src_batch.size() == currentBatchSize());

    // NOTE: `1` is used here as updateKvCacheBlocks is called after updateOutput,
    // in which the seqLength has already increased
    const int  cached_seq_len        = seqLength() - 1;
    const int  valid_tail_tokens     = cached_seq_len % seqSizePerBlock();
    const bool is_seq_len_misaligned = valid_tail_tokens != 0;

    return stream_cache_resource_->updateKVBlock(block_src_batch, is_seq_len_misaligned, valid_tail_tokens);
}

std::optional<ErrorInfo> GenerateStream::updateNormalLogitProcessorStatus(const StreamUpdateInfo& update_info) {
    updateLogitProcessorMultiSeqStatus(update_info.src_batch_indices);
    RTP_LLM_CHECK(update_info.new_tokens.size(0) == currentBatchSize());
    return updateLogitProcessorStatus(update_info.new_tokens, update_info.num_new_tokens);
}

std::optional<ErrorInfo> GenerateStream::updateLogitProcessorStatus(const torch::Tensor& new_tokens,
                                                                    int32_t              num_new_tokens) {
    RTP_LLM_PROFILE_FUNCTION();
    if (num_new_tokens <= 0) {
        return std::nullopt;
    }
    for (const auto& logit_processor_ptr : sampling_state_.logits_processors) {
        auto error = logit_processor_ptr->updateStatus(new_tokens, num_new_tokens);
        if (error.has_value()) {
            return error;
        }
    }
    return validateLogitsProcessorState();
}

bool GenerateStream::xgrammarUpdateTimedOut() const {
    for (const auto& processor : sampling_state_.logits_processors) {
        const auto* grammar = dynamic_cast<GrammarLogitsProcessor*>(processor.get());
        if (grammar && grammar->updateTimedOut()) {
            return true;
        }
    }
    return false;
}

void GenerateStream::updateLogitProcessorMultiSeqStatus(const torch::Tensor& src_batch_indices) {
    RTP_LLM_PROFILE_FUNCTION();
    if (!src_batch_indices.defined() || !hasNumBeams()) {
        return;
    }

    auto*            data = src_batch_indices.data_ptr<int32_t>();
    std::vector<int> src_batch_indices_vec(data, data + src_batch_indices.numel());
    RTP_LLM_CHECK(src_batch_indices_vec.size() == currentBatchSize());

    for (const auto& logit_processor_ptr : sampling_state_.logits_processors) {
        logit_processor_ptr->updateMultiSeqStatus(src_batch_indices_vec);
    }
}

std::optional<ErrorInfo> GenerateStream::validateLogitsProcessorState() {
    if (hasErrorWithoutLock()) {
        return std::nullopt;
    }

    const auto  stream_output_len = static_cast<int64_t>(outputTokenLen());
    const auto& processors        = sampling_state_.logits_processors;
    for (size_t i = 0; i < processors.size(); ++i) {
        const auto& processor            = processors[i];
        const auto  processor_output_len = processor->committedOutputLen();
        if (processor_output_len.has_value() && processor_output_len.value() != stream_output_len) {
            return ErrorInfo(ErrorCode::UNKNOWN_ERROR,
                             "logits processor committed output length mismatch: processor_index=" + std::to_string(i)
                                 + ", processor=" + std::to_string(processor_output_len.value())
                                 + ", stream_output=" + std::to_string(stream_output_len));
        }
    }
    return std::nullopt;
}

void GenerateStream::setLoss(const torch::Tensor& loss) {
    RTP_LLM_PROFILE_FUNCTION();
    auto loss_cpu  = loss.is_cuda() ? loss.cpu() : loss;
    auto loss_size = loss_cpu.numel();
    RTP_LLM_CHECK(loss_index_ + loss_size < inputLength());
    memcpy(loss_.data_ptr<float>() + loss_index_, loss_cpu.data_ptr<float>(), loss_size * sizeof(float));
    loss_index_ += loss_size;
}

void GenerateStream::setSoftmaxProbs(const torch::Tensor& softmax_probs,
                                     int                  start_pos,
                                     const torch::Tensor& src_batch_indices) {
    RTP_LLM_PROFILE_FUNCTION();
    auto& softmax_probs_ = sampling_state_.softmax_probs;
    RTP_LLM_CHECK(softmax_probs_.defined());
    auto probs_cpu = softmax_probs.to(torch::kCPU, torch::kFloat32).contiguous();
    RTP_LLM_CHECK(probs_cpu.dim() == 2);
    RTP_LLM_CHECK(probs_cpu.size(0) == currentBatchSize());
    auto num_probs = probs_cpu.size(1);
    RTP_LLM_CHECK(start_pos >= 0);
    RTP_LLM_CHECK(start_pos + num_probs <= softmax_probs_.size(1));
    RTP_LLM_CHECK(currentBatchSize() <= softmax_probs_.size(0));

    if (src_batch_indices.defined()) {
        auto indices_cpu = src_batch_indices.to(torch::kCPU, torch::kLong).contiguous();
        RTP_LLM_CHECK(indices_cpu.dim() == 1);
        RTP_LLM_CHECK(indices_cpu.numel() == currentBatchSize());
        RTP_LLM_CHECK(indices_cpu.min().item<int64_t>() >= 0);
        RTP_LLM_CHECK(indices_cpu.max().item<int64_t>() < softmax_probs_.size(0));

        if (start_pos > 0) {
            auto history = softmax_probs_.narrow(1, 0, start_pos).index_select(0, indices_cpu);
            softmax_probs_.narrow(0, 0, currentBatchSize()).narrow(1, 0, start_pos).copy_(history);
        }
    }

    softmax_probs_.narrow(0, 0, currentBatchSize()).narrow(1, start_pos, num_probs).copy_(probs_cpu);
}


torch::Tensor GenerateStream::getLoss() {
    return loss_;
}

torch::Tensor GenerateStream::getLastHiddenStates() const {
    return last_hidden_states_;
}

torch::Tensor GenerateStream::getSoftmaxProbs() {
    return sampling_state_.softmax_probs;
}

torch::Tensor GenerateStream::getTokenLogProbs() const {
    return token_logprobs_;
}

torch::Tensor GenerateStream::getTopLogprobTokenIds() const {
    return top_logprob_token_ids_;
}

torch::Tensor GenerateStream::getTopLogProbs() const {
    return top_logprobs_;
}

void GenerateStream::setMetricsReporter(kmonitor::MetricsReporterPtr metrics_reporter) {
    metrics_reporter_ = metrics_reporter;
}

void GenerateStream::reportMetricOnce() {
    if (metrics_reported_) {
        return;
    }
    metrics_reported_ = true;
    reportMetric();
}

void GenerateStream::reportMetric() {
    reportStreamMetrics();
    stream_cache_resource_->reportCacheReuseMetrics();
}

void GenerateStream::reportStreamMetrics() {
    RTP_LLM_PROFILE_FUNCTION();
    if (metrics_reporter_) {
        const auto error_info = statusInfo();
        const auto error_code = error_info.code();
        const bool cancelled  = error_code == ErrorCode::CANCELLED;
        const bool timeout    = error_code == ErrorCode::GENERATE_TIMEOUT;
        const bool malloc_terminal_failed =
            error_code == ErrorCode::MALLOC_FAILED || error_code == ErrorCode::DECODE_MALLOC_FAILED;
        RtpLLMStreamMetricsCollector collector;
        collector.qps                        = true;
        collector.cancel_qps                 = cancelled;
        collector.error_qps                  = error_info.hasError() && !cancelled;
        collector.is_streaming_qps           = generate_input_->generate_config->is_streaming;
        collector.not_streaming_qps          = !generate_input_->generate_config->is_streaming;
        collector.kv_cache_malloc_failed_qps = malloc_terminal_failed;
        if (getStatus() == StreamState::FINISHED || cancelled || timeout) {
            const int64_t initial_reuse_length = initialReuseLength();
            collector.reuse_length             = initial_reuse_length;
            collector.input_token_length       = inputLength();
            collector.effective_context_length =
                std::max<int64_t>(0, collector.input_token_length - initial_reuse_length);
            collector.output_token_length    = outputTokenLen();
            collector.iterate_count          = iter_count_;
            collector.query_batch_size       = maxBatchSize();
            collector.total_latency_us       = autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_;
            collector.first_token_latency_us = complete_token_ids_->firstTokenLatencyUs();
            RTP_LLM_LOG_DEBUG(
                "stream [%s] report first latency us = %ld", streamLogTag().c_str(), collector.first_token_latency_us);
            collector.wait_latency_us = wait_time_us_;
            if (scheduler_enqueue_time_us_ > 0 && can_run_time_us_ > scheduler_enqueue_time_us_) {
                collector.enqueue_to_canrun_us = can_run_time_us_ - scheduler_enqueue_time_us_;
            }
            if (can_run_time_us_ > 0 && first_running_time_us_ > can_run_time_us_) {
                collector.canrun_to_running_us = first_running_time_us_ - can_run_time_us_;
            }
            collector.loading_cache_latency_us = loading_cache_latency_us_;
            collector.load_done_to_running_us  = load_done_to_running_us_;
            collector.batch_with_prefill_times = batch_with_prefill_times_;
            collector.batch_with_prefill_len   = batch_with_prefill_len_;
            collector.malloc_failed_times      = stream_cache_resource_->mallocFailedTimes();
            if (timeout) {
                collector.timeout_latency_us = getTimeoutMs() * 1000;
            }
        }
        // Timeout is an additional dimension; preserve request priority for
        // every terminal outcome, including cancellation and errors.
        kmonitor::MetricsTags tags(buildStreamMetricTagMap(priority(), timeout));
        metrics_reporter_->report<RtpLLMStreamMetrics, RtpLLMStreamMetricsCollector>(&tags, &collector);
    }
}

std::string GenerateStream::debugString() const {
    std::stringstream debug_string;
    debug_string << "GenerateStream {"
                 << "generate_input:" << generate_input_->debugString() << ", max_seq_len:" << max_seq_len_
                 << ", input_length:" << inputLength() << ", seq_length:" << seqLength()
                 << ", reuse_length:" << reuse_length_ << ", current_batch_size:" << currentBatchSize()
                 << ", next_batch_size:" << nextBatchSize() << ", need_release_resource: " << need_release_resource_
                 << ", sp_edit_search_index: " << sp_edit_search_index_ << ", mtp token indices" << mtp_token_index_
                 << ", contain_propose_token: " << contain_propose_token_ << ", propose_token: " << propose_token_;

    for (int i = 0; i < propose_token_.size(); i++) {
        debug_string << propose_token_[i] << " ";
    }
    if (last_hidden_states_.defined()) {
        debug_string << ", hidden_state_token_num: " << last_hidden_states_.size(0);
    }
    debug_string << ", complete_token_ids: [";
    for (size_t i = 0; i < complete_token_ids_->batchSize(); i++) {
        debug_string << complete_token_ids_->toString(i) << ",";
    }

    const auto& cum_log_probs_ = sampling_state_.cum_log_probs;
    debug_string << ", cum_log_probs: [";
    if (cum_log_probs_.defined()) {
        auto cpu = cum_log_probs_.cpu().contiguous();
        for (int64_t i = 0; i < cpu.numel(); ++i) {
            if (i > 0)
                debug_string << ", ";
            debug_string << cpu.data_ptr<float>()[i];
        }
    }
    debug_string << "]";
    debug_string << ", stream_cache_resource: " << stream_cache_resource_->debugString();

    debug_string << "}";

    return debug_string.str();
}

int GenerateStream::reuseBlockSize() const {
    int reuse_length       = reuseLength();
    int seq_size_per_block = seqSizePerBlock();
    return reuse_length / seq_size_per_block;
}

void GenerateStream::setSeqLength(int seq_length) {
    complete_token_ids_->setSeqLength(seq_length);
}

void GenerateStream::setPerfTest(bool perf_test) {
    perf_test_ = perf_test;
}

void GenerateStream::setIsContextStream(bool is_context_stream) {
    is_context_stream_->store(is_context_stream, std::memory_order_release);
}

StreamCacheResource& GenerateStream::streamCacheResource() {
    return *stream_cache_resource_;
}

void GenerateStream::CopyOnWrite(const GenerateStream& other_stream, bool copy_loss, bool share) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("GenerateStream::CopyOnWrite(copy_loss=%d, share=%d)", copy_loss, share);
    hidden_state_capture_reservation_.reset();
    complete_token_ids_ = make_shared<CompleteTokenIds>(*other_stream.complete_token_ids_, share);
    grpc_normal_device_state_pending_ =
        std::make_shared<std::atomic<bool>>(other_stream.hasGrpcNormalDeviceStatePending());
    sampling_state_.cum_log_probs = other_stream.sampling_state_.cum_log_probs.clone();
    token_logprobs_ = other_stream.token_logprobs_.defined() ? other_stream.token_logprobs_.clone() : torch::Tensor();
    top_logprob_token_ids_ =
        other_stream.top_logprob_token_ids_.defined() ? other_stream.top_logprob_token_ids_.clone() : torch::Tensor();
    top_logprobs_ = other_stream.top_logprobs_.defined() ? other_stream.top_logprobs_.clone() : torch::Tensor();
    logprobs_history_size_    = other_stream.logprobs_history_size_;
    logprobs_content_started_ = std::make_shared<std::atomic<bool>>(other_stream.hasLogprobsContentStarted());
    if (other_stream.calculateLoss() && copy_loss) {
        loss_ = other_stream.loss_.clone();
    } else {
        loss_ = torch::Tensor();
    }
}

GenerateStream::TimeInfo GenerateStream::getTimeInfo() {
    std::lock_guard<std::mutex> lock(*mutex_);
    const auto                  first_token_time_us = complete_token_ids_->firstTokenTimeUs();

    TimeInfo time_info;
    time_info.begin_time_us           = begin_time_us_;
    time_info.wait_time_us            = wait_time_us_;
    time_info.running_started         = running_started_;
    time_info.running_started_time_us = running_started_time_us_;
    time_info.first_token_committed   = first_token_time_us > 0;
    time_info.first_token_time_us     = first_token_time_us;
    // BatchDecodeScheduler can reset begin_time_us_ after the first token commits.
    // Preserve the latency recorded at commit for metrics and aux_info.
    time_info.first_token_rt_us           = complete_token_ids_->firstTokenLatencyUs();
    time_info.generation_done             = generation_done_;
    time_info.generation_done_time_us     = generation_done_time_us_;
    time_info.scheduler_enqueue_time_us   = scheduler_enqueue_time_us_;
    time_info.can_run_time_us             = can_run_time_us_;
    time_info.kv_ready_time_us            = kv_ready_time_us_;
    time_info.prefill_previous_release_us = prefill_previous_release_us_;
    time_info.prefill_dispatch_time_us    = prefill_dispatch_time_us_;
    time_info.prefill_forward_time_us     = prefill_forward_time_us_;
    time_info.cache_exposed_wait_us       = cache_exposed_wait_us_;
    if (cache_exposed_wait_start_us_ > 0) {
        time_info.cache_exposed_wait_us +=
            std::max<int64_t>(0, autil::TimeUtility::currentTimeInMicroSeconds() - cache_exposed_wait_start_us_);
    }
    time_info.initial_kv_allocation_rt_us = generate_status_->initial_kv_allocation_rt_us;
    time_info.loading_cache_start_time_us = loading_cache_start_time_us_;
    time_info.loading_cache_done_time_us  = loading_cache_done_time_us_;
    time_info.loading_cache_succeeded     = loading_cache_succeeded_;
    return time_info;
}

bool GenerateStream::queryPdSep() const {
    return generate_input_->generate_config->pd_separation;
}

void GenerateStream::incBatchWithPrefillTimes(int32_t times) {
    batch_with_prefill_times_ += times;
}

void GenerateStream::incBatchWithPrefillLen(int32_t len) {
    batch_with_prefill_len_ += len;
}

void GenerateStream::markSubGenerateFinished(size_t batch_id) {
    RTP_LLM_CHECK(batch_id < sub_generate_status_.size());
    sub_generate_status_[batch_id] = StreamState::FINISHED;
    if (!hasNumBeams() && sub_generate_output_lengths_[batch_id] < 0) {
        sub_generate_output_lengths_[batch_id] = static_cast<int64_t>(outputTokenLen());
    }
}

int64_t GenerateStream::subGenerateOutputLength(size_t batch_id) const {
    RTP_LLM_CHECK(batch_id < sub_generate_output_lengths_.size());
    const auto terminal_length = sub_generate_output_lengths_[batch_id];
    return !hasNumBeams() && terminal_length >= 0 ? terminal_length : static_cast<int64_t>(outputTokenLen());
}

void GenerateStream::fillSubGenerateStatus(StreamState state) {
    for (size_t i = 0; i < sub_generate_status_.size(); ++i) {
        if (state == StreamState::FINISHED) {
            markSubGenerateFinished(i);
        } else {
            sub_generate_status_[i] = state;
        }
    }
}

void GenerateStream::resizeSubGenerateStatus(size_t new_size) {
    if (sub_generate_status_.size() != new_size) {
        size_t old_size = sub_generate_status_.size();
        sub_generate_status_.resize(new_size);
        sub_generate_output_lengths_.resize(new_size, -1);
        for (size_t i = old_size; i < new_size; ++i) {
            sub_generate_status_[i] = StreamState::RUNNING;
        }
    }
}

std::pair<std::string, uint32_t> GenerateStream::prefillAddr() const {
    for (const auto& role_addr : generate_input_->generate_config->role_addrs) {
        if (role_addr.role == RoleType::PREFILL) {
            return std::make_pair(role_addr.ip, role_addr.grpc_port);
        }
    }

    return std::make_pair("", 0);
}

bool GenerateStream::hasLogprobsContentStarted() const {
    return logprobs_content_started_->load(std::memory_order_acquire);
}

void GenerateStream::updateLogprobsContentStarted(int old_seq_length) {
    if (hasLogprobsContentStarted()) {
        return;
    }
    const auto& config = *generate_input_->generate_config;
    if (!config.return_logprobs || !config.in_think_mode || config.end_think_token_ids.empty()) {
        return;
    }

    RTP_LLM_CHECK_WITH_INFO(currentBatchSize() == 1,
                            "content logprob phase tracking only supports single-sequence generation");
    const auto&    close_ids = config.end_think_token_ids;
    const int32_t* token_ids = complete_token_ids_->data(0);
    for (int32_t end = std::max(old_seq_length, inputLength()); end < seqLength(); ++end) {
        const int32_t begin = end + 1 - static_cast<int32_t>(close_ids.size());
        if (begin >= inputLength() && std::equal(close_ids.begin(), close_ids.end(), token_ids + begin)) {
            logprobs_content_started_->store(true, std::memory_order_release);
            return;
        }
    }
}

int32_t GenerateStream::logprobsContentOffset(const torch::Tensor& candidate_tokens, int32_t num_new_tokens) const {
    RTP_LLM_CHECK(num_new_tokens >= 0);
    if (num_new_tokens == 0 || hasLogprobsContentStarted()) {
        return 0;
    }

    const auto& config = *generate_input_->generate_config;
    if (!config.in_think_mode || config.end_think_token_ids.empty()) {
        return num_new_tokens;
    }
    RTP_LLM_CHECK(candidate_tokens.defined());
    RTP_LLM_CHECK_WITH_INFO(currentBatchSize() == 1 && nextBatchSize() == 1,
                            "content logprob offset only supports single-sequence generation");

    auto tokens_cpu          = candidate_tokens.is_cuda() ? candidate_tokens.cpu() : candidate_tokens;
    tokens_cpu               = tokens_cpu.to(torch::kInt32).contiguous();
    const int32_t* token_ptr = nullptr;
    if (tokens_cpu.dim() == 1) {
        RTP_LLM_CHECK(num_new_tokens <= tokens_cpu.size(0));
        token_ptr = tokens_cpu.data_ptr<int32_t>();
    } else {
        RTP_LLM_CHECK(tokens_cpu.dim() == 2);
        RTP_LLM_CHECK(tokens_cpu.size(0) == 1);
        RTP_LLM_CHECK(num_new_tokens <= tokens_cpu.size(1));
        token_ptr = tokens_cpu.data_ptr<int32_t>();
    }

    const auto&   close_ids      = config.end_think_token_ids;
    const auto*   history        = complete_token_ids_->data(0);
    const int32_t history_length = seqLength();
    for (int32_t end = 0; end < num_new_tokens; ++end) {
        const int32_t begin   = end + 1 - static_cast<int32_t>(close_ids.size());
        bool          matches = true;
        for (size_t index = 0; index < close_ids.size(); ++index) {
            const int32_t candidate_pos = begin + static_cast<int32_t>(index);
            const int32_t history_pos   = history_length + candidate_pos;
            if (candidate_pos < 0 && history_pos < inputLength()) {
                matches = false;
                break;
            }
            const int32_t token = candidate_pos < 0 ? history[history_pos] : token_ptr[candidate_pos];
            if (token != close_ids[index]) {
                matches = false;
                break;
            }
        }
        if (matches)
            return end + 1;
    }
    return num_new_tokens;
}

void GenerateStream::setLogProbs(const torch::Tensor& token_logprobs,
                                 const torch::Tensor& top_logprob_token_ids,
                                 const torch::Tensor& top_logprobs,
                                 const torch::Tensor& src_batch_indices,
                                 int                  start_pos) {
    RTP_LLM_PROFILE_FUNCTION();
    // D2H belongs at the batch executor/dispatcher boundary. Doing it here
    // would serialize three blocking copies for every stream and every step.
    RTP_LLM_CHECK(!token_logprobs.is_cuda());
    RTP_LLM_CHECK(!top_logprob_token_ids.is_cuda());
    RTP_LLM_CHECK(!top_logprobs.is_cuda());
    RTP_LLM_CHECK(!src_batch_indices.defined() || !src_batch_indices.is_cuda());

    auto token_logprobs_cpu = token_logprobs.contiguous();
    auto top_token_ids_cpu  = top_logprob_token_ids.contiguous();
    auto top_logprobs_cpu   = top_logprobs.contiguous();

    RTP_LLM_CHECK(token_logprobs_cpu.dim() == 2);
    RTP_LLM_CHECK(top_token_ids_cpu.dim() == 3);
    RTP_LLM_CHECK(top_logprobs_cpu.dim() == 3);
    RTP_LLM_CHECK(token_logprobs_cpu.scalar_type() == torch::kFloat32);
    RTP_LLM_CHECK(top_token_ids_cpu.scalar_type() == torch::kInt32);
    RTP_LLM_CHECK(top_logprobs_cpu.scalar_type() == torch::kFloat32);
    RTP_LLM_CHECK(token_logprobs_cpu.size(0) == currentBatchSize());
    RTP_LLM_CHECK(top_token_ids_cpu.size(0) == token_logprobs_cpu.size(0));
    RTP_LLM_CHECK(top_logprobs_cpu.size(0) == token_logprobs_cpu.size(0));
    RTP_LLM_CHECK(top_token_ids_cpu.size(1) == token_logprobs_cpu.size(1));
    RTP_LLM_CHECK(top_logprobs_cpu.size(1) == token_logprobs_cpu.size(1));
    const int64_t configured_top_logprobs =
        std::min<int64_t>(std::max<int64_t>(generate_input_->generate_config->top_logprobs, 0),
                          output_vocab_size_ > 0 ? output_vocab_size_ : vocab_size_);
    RTP_LLM_CHECK(top_token_ids_cpu.size(2) == configured_top_logprobs);
    RTP_LLM_CHECK(top_logprobs_cpu.size(2) == configured_top_logprobs);
    RTP_LLM_CHECK(start_pos >= inputLength());
    RTP_LLM_CHECK_WITH_INFO(!hasNumBeams() && numReturnSequences() <= 1,
                            "content logprob history only supports single-sequence generation");
    RTP_LLM_CHECK(!src_batch_indices.defined());

    const int64_t num_new_tokens           = token_logprobs_cpu.size(1);
    const int64_t history_start_pos        = logprobs_history_size_;
    const int64_t required_capacity        = history_start_pos + num_new_tokens;
    const int64_t physical_output_capacity = std::max<int64_t>(max_seq_len_ - inputLength(), 0);
    RTP_LLM_CHECK(required_capacity <= physical_output_capacity);

    if (!token_logprobs_.defined()) {
        const int64_t requested_output_capacity = std::min<int64_t>(
            std::max<int64_t>(generate_input_->generate_config->max_new_tokens, 0), physical_output_capacity);
        const int64_t initial_capacity = std::min<int64_t>(
            physical_output_capacity,
            std::max<int64_t>(required_capacity,
                              std::min<int64_t>(requested_output_capacity, kInitialLogprobsHistoryCapacity)));
        token_logprobs_        = torch::zeros({1, initial_capacity}, torch::kFloat32);
        top_logprob_token_ids_ = torch::zeros({1, initial_capacity, configured_top_logprobs}, torch::kInt32);
        top_logprobs_          = torch::zeros({1, initial_capacity, configured_top_logprobs}, torch::kFloat32);
    }

    RTP_LLM_CHECK(top_logprob_token_ids_.defined());
    RTP_LLM_CHECK(top_logprobs_.defined());
    // Once content starts, history grows geometrically in content-relative
    // coordinates; reasoning tokens consume no slots.
    if (required_capacity > token_logprobs_.size(1)) {
        const int64_t old_capacity = token_logprobs_.size(1);
        const int64_t new_capacity = std::min<int64_t>(
            physical_output_capacity, std::max<int64_t>(required_capacity, std::max<int64_t>(old_capacity * 2, 1)));
        auto new_token_logprobs = torch::zeros({token_logprobs_.size(0), new_capacity}, token_logprobs_.options());
        auto new_top_logprob_token_ids =
            torch::zeros({top_logprob_token_ids_.size(0), new_capacity, top_logprob_token_ids_.size(2)},
                         top_logprob_token_ids_.options());
        auto new_top_logprobs =
            torch::zeros({top_logprobs_.size(0), new_capacity, top_logprobs_.size(2)}, top_logprobs_.options());
        if (old_capacity > 0) {
            new_token_logprobs.narrow(1, 0, old_capacity).copy_(token_logprobs_);
            new_top_logprob_token_ids.narrow(1, 0, old_capacity).copy_(top_logprob_token_ids_);
            new_top_logprobs.narrow(1, 0, old_capacity).copy_(top_logprobs_);
        }
        token_logprobs_        = std::move(new_token_logprobs);
        top_logprob_token_ids_ = std::move(new_top_logprob_token_ids);
        top_logprobs_          = std::move(new_top_logprobs);
    }

    token_logprobs_.narrow(1, history_start_pos, num_new_tokens).copy_(token_logprobs_cpu);
    top_logprob_token_ids_.narrow(1, history_start_pos, num_new_tokens).copy_(top_token_ids_cpu);
    top_logprobs_.narrow(1, history_start_pos, num_new_tokens).copy_(top_logprobs_cpu);
    logprobs_history_size_ += num_new_tokens;
}

}  // namespace rtp_llm
