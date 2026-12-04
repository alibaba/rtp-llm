#include "rtp_llm/cpp/engine_base/schedulers/FIFOSchedulerBase.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <string_view>
#include <unordered_set>
#include <sstream>

#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

using namespace std;
namespace rtp_llm {

int64_t computeChunkGrant(int64_t budget, int64_t rows, int64_t remaining, int64_t block_size) {
    if (budget <= 0 || rows <= 0 || remaining <= 0 || block_size <= 0) {
        return 0;
    }

    const int64_t max_len = budget / rows;
    return remaining <= max_len ? remaining : (max_len / block_size) * block_size;
}

int64_t FIFOSchedulerBase::computeMaterializedChunkGrant(
    const GenerateStreamPtr& stream, int64_t budget, int64_t rows, int64_t reuse,
    int64_t remaining, int64_t block_size, bool allow_exceed_budget) const {
    const bool reuse_cache       = stream->streamCacheResource().reuseCache();
    bool       has_cyclic_banks  = false;
    if (cache_manager_ && cache_manager_->initialized() && !stream->isFakeStream()
        && stream->streamCacheResource().curBlocksNum() > 0 && stream->maxChunkSize() > 0 && rows > 0) {
        const auto& cfg = cache_manager_->cacheConfig();
        for (const auto& g : cfg.groups()) {
            const int group_reserve =
                cfg.isLinearReplayGroup(static_cast<int>(cfg.topology().groupIdForTag(g.tag)))
                    ? 0
                    : static_cast<int>(stream->reserveStep());
            if (g.chunkCacheBlockCount(stream->seqLength(), stream->maxChunkSize(), reuse_cache, group_reserve) > 0) {
                has_cyclic_banks       = true;
                const int64_t max_chunk = stream->maxChunkSize();
                if (max_chunk <= std::numeric_limits<int64_t>::max() / rows) {
                    budget = std::min(budget, max_chunk * rows);
                }
                break;
            }
        }
    }
    const int64_t raw_grant = computeChunkGrant(budget, rows, remaining, block_size);
    if (raw_grant <= 0 || raw_grant == remaining || !cache_manager_ || !cache_manager_->initialized()
        || stream->isFakeStream() || stream->streamCacheResource().curBlocksNum() <= 0)
        return raw_grant;
    const auto cp_mapper = cache_manager_->cpSlotMapper();
    if (cp_mapper && cp_mapper->isSharded()) return raw_grant;

    const auto& cfg = cache_manager_->cacheConfig();
    std::vector<std::string_view> sparse_tags;
    for (const auto& g : cfg.groups()) {
        if (g.policy.group_type == CacheGroupType::LINEAR && !g.policy.shared_chunk_state
            && static_cast<int64_t>(g.seqSizePerBlock()) == block_size
            && g.chunkCacheBlockCount(stream->seqLength(), stream->maxChunkSize(), reuse_cache, static_cast<int>(stream->reserveStep())) == 0)
            sparse_tags.push_back(g.tag);
    }
    if (sparse_tags.empty()) return raw_grant;

    const auto& kv = stream->streamCacheResource().kvCache();
    auto is_mat = [&](size_t pos) {
        for (const auto tag : sparse_tags) {
            const auto& blocks = kv.blocks(0, tag);
            if (pos >= blocks.size() || isNullBlockIdx(blocks[pos]) || blocks[pos] <= 0) return false;
        }
        return true;
    };
    const size_t min_pos = static_cast<size_t>(reuse / block_size), max_pos = static_cast<size_t>((reuse + raw_grant) / block_size - 1);
    for (size_t pos = max_pos + 1; pos-- > min_pos;)
        if (is_mat(pos)) return static_cast<int64_t>(pos + 1) * block_size - reuse;
    if (!allow_exceed_budget) return 0;
    const size_t total_full = static_cast<size_t>(stream->seqLength() / block_size);
    int64_t cand = remaining;
    for (size_t pos = max_pos + 1; pos < total_full; ++pos)
        if (is_mat(pos)) { cand = static_cast<int64_t>(pos + 1) * block_size - reuse; break; }
    return ((max_batch_tokens_size_ > 0 && cand > static_cast<int64_t>(max_batch_tokens_size_) / rows)
            || (has_cyclic_banks && cand > stream->maxChunkSize()))
               ? 0
               : cand;
}

FIFOSchedulerBase::FIFOSchedulerBase(const RuntimeConfig&                   runtime_config,
                                     const ModelConfig&                     model_config,
                                     const PDSepConfig&                     pd_sep_config,
                                     const ParallelismConfig&               parallelism_config,
                                     const std::shared_ptr<KVCacheManager>& cache_manager,
                                     const kmonitor::MetricsReporterPtr     metrics_reporter):
    pd_sep_config_(pd_sep_config),
    cache_manager_(cache_manager),
    max_seq_len_(model_config.max_seq_len),
    max_batch_tokens_size_(runtime_config.fifo_scheduler_config.max_batch_tokens_size),
    max_generate_batch_size_(runtime_config.max_generate_batch_size),
    force_single_prefill_((parallelism_config.prefill_cp_config.is_enabled()
                           && runtime_config.fifo_scheduler_config.cp_force_single_prefill)
                          || runtime_config.fifo_scheduler_config.force_single_prefill),
    max_inited_kv_cache_streams_(
        std::max<int64_t>(runtime_config.fifo_scheduler_config.max_inited_kv_cache_streams, 0)),
    prefill_chunk_size_(runtime_config.fifo_scheduler_config.prefill_chunk_size),
    need_fill_fake_stream_(parallelism_config.dp_size > 1 && parallelism_config.tp_rank == 0),
    metrics_reporter_(metrics_reporter) {}

bool FIFOSchedulerBase::empty() {
    lock_guard<mutex> lock(lock_);
    return waiting_streams_.empty() && loading_cache_streams_.empty() && running_streams_.empty()
           && extraOnflightStreams() == 0;
}

void FIFOSchedulerBase::cancelStreams(std::list<GenerateStreamPtr>& streams) {
    for (auto& stream : streams) {
        stream->reportError(ErrorCode::CANCELLED, "scheduler stopped");
        stream->moveToNext();
    }
    streams.clear();
}

bool FIFOSchedulerBase::refreshAndReapTerminalStreams(std::list<GenerateStreamPtr>& streams) {
    bool reaped = false;
    for (auto it = streams.begin(); it != streams.end();) {
        auto& stream = *it;
        if (!stream->isFinished()) {
            stream->checkTimeoutAndHasError();
            if (!stream->hasError() && !stream->hasEvent(StreamEvents::GenerateDone)) {
                ++it;
                continue;
            }
            const auto new_state = stream->moveToNext();
            if (new_state != StreamState::FINISHED) {
                RTP_LLM_LOG_ERROR("Unexpected state %d when reaping terminal stream [%ld]",
                                  static_cast<int>(new_state),
                                  stream->streamId());
                ++it;
                continue;
            }
        }
        it     = streams.erase(it);
        reaped = true;
    }
    return reaped;
}

absl::Status FIFOSchedulerBase::requestStop() {
    {
        lock_guard<mutex> lock(lock_);
        stop_ = true;
    }
    cond_.notify_all();
    return absl::OkStatus();
}

absl::Status FIFOSchedulerBase::stop() {
    RTP_LLM_LOG_INFO("stop %s", schedulerName());
    {
        lock_guard<mutex> lock(lock_);
        stop_ = true;
        cancelStreams(waiting_streams_);
        cancelStreams(loading_cache_streams_);
        cancelStreams(running_streams_);
        cancelExtraStreams();
    }
    cond_.notify_all();
    return absl::OkStatus();
}

int64_t FIFOSchedulerBase::lastScheduleTime() {
    return empty() ? autil::TimeUtility::currentTimeInMilliSeconds() : last_schedule_time_.load();
}

bool FIFOSchedulerBase::checkInputLength(const GenerateStreamPtr& stream) {
    const auto input_length = static_cast<size_t>(stream->inputLength());
    const auto reserve_step = stream->reserveStep();
    if (reserve_step > 0) {
        if (input_length >= max_seq_len_) {
            const auto allowed = reserve_step <= max_seq_len_ ? max_seq_len_ - reserve_step : 0;
            stream->reportError(ErrorCode::LONG_PROMPT_ERROR, autil::StringUtil::formatString(
                "input len %zu with speculative reserve_step %zu exceeds max seq len %zu, allowed max input len for speculative decoding is %zu",
                input_length, reserve_step, max_seq_len_, allowed));
            return false;
        }
        const size_t max_reserve_step = max_seq_len_ - input_length;
        if (reserve_step > max_reserve_step) {
            RTP_LLM_LOG_DEBUG("clamping stream [%ld] speculative reserve_step from %zu to %zu (input_length=%zu, max_seq_len=%zu)",
                              stream->streamId(), reserve_step, max_reserve_step, input_length, max_seq_len_);
            stream->setReserveStep(max_reserve_step);
        }
    }
    if (stream->inputLength() > cache_manager_->maxAvailableTokensNum()) {
        stream->reportError(ErrorCode::EXCEEDS_KV_CACHE_MAX_LEN,
                            "input len " + std::to_string(stream->inputLength())
                                + " is greater than kv cache max available tokens num "
                                + std::to_string(cache_manager_->maxAvailableTokensNum()));
        return false;
    }
    return true;
}

absl::Status FIFOSchedulerBase::checkChunkedPrefillRequest(const GenerateStreamPtr& stream) {
    if (!stream->chunkedPrefillEnabled()) {
        return absl::OkStatus();
    }

    const auto& cache_config = cache_manager_->cacheConfig();
    const auto  cp_mapper    = cache_manager_->cpSlotMapper();
    const bool  reuse_cache  = stream->streamCacheResource().reuseCache();
    const int64_t seq_length = stream->seqLength();
    const int64_t rows       = stream->currentBatchSize();
    const int64_t block_size = stream->seqSizePerBlock();
    if (seq_length > 0 && rows > 0 && block_size > 0) {
        for (const auto& group : cache_config.groups()) {
            const bool linear_reuse = reuse_cache && group.policy.enable_prefix_reuse
                                      && group.policy.group_type == CacheGroupType::LINEAR;
            std::string error_msg;
            const bool  sparse_reuse =
                reuse_cache && group.policy.enable_prefix_reuse && group.policy.group_type != CacheGroupType::FULL;
            const int64_t prompt_blocks = (seq_length + group.seqSizePerBlock() - 1) / group.seqSizePerBlock();
            if (sparse_reuse && cache_config.reuse_cache_tail_blocks < prompt_blocks) {
                error_msg = "[chunked_prefill] cache group [" + group.tag
                            + "] requires reuse_cache_tail_blocks >= " + std::to_string(prompt_blocks) + ", got "
                            + std::to_string(cache_config.reuse_cache_tail_blocks);
            } else if (cp_mapper && cp_mapper->isSharded() && group.policy.group_type != CacheGroupType::FULL
                       && group.policy.cp_mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN) {
                error_msg = "[chunked_prefill] cache group [" + group.tag
                            + "] does not support BLOCK_ROUND_ROBIN with CP cache sharding";
            } else if (group.policy.shared_chunk_state
                       && (block_size % 128 != 0 || group.seqSizePerBlock() % 128 != 0)) {
                error_msg = "[chunked_prefill] shared state cache group [" + group.tag
                            + "] requires 128-token aligned base and group blocks (base=" + std::to_string(block_size)
                            + ", group=" + std::to_string(group.seqSizePerBlock()) + ")";
            } else if (linear_reuse && group.seqSizePerBlock() % 64 != 0) {
                error_msg = "[chunked_prefill] LINEAR cache reuse requires 64-token aligned group blocks, got "
                            + std::to_string(group.seqSizePerBlock());
            } else if (group.policy.group_type != CacheGroupType::FULL && !group.policy.shared_chunk_state
                       && block_size % group.seqSizePerBlock() != 0) {
                // Prefix reuse still requires chunk boundaries to align to native sparse blocks.
                error_msg = "[chunked_prefill] cache group [" + group.tag
                            + "] requires base block size to be a multiple of group block size (base="
                            + std::to_string(block_size) + ", group=" + std::to_string(group.seqSizePerBlock()) + ")";
            } else {
                continue;
            }
            stream->reportError(ErrorCode::INVALID_PARAMS, error_msg);
            return absl::InvalidArgumentError(error_msg);
        }
        return absl::OkStatus();
    }

    std::ostringstream error_msg;
    error_msg << "[chunked_prefill] invalid request shape: seq_length=" << seq_length << ", rows=" << rows
              << ", block_size=" << block_size;
    stream->reportError(ErrorCode::ERROR_GENERATE_CONFIG_FORMAT, error_msg.str());
    return absl::InvalidArgumentError(error_msg.str());
}

absl::Status FIFOSchedulerBase::enqueue(const GenerateStreamPtr& stream) {
    RTP_LLM_PROFILE_FUNCTION();
    if (!checkInputLength(stream)) {
        return absl::InvalidArgumentError("Check input length failed");
    }
    auto chunk_status = checkChunkedPrefillRequest(stream);
    if (!chunk_status.ok()) {
        return chunk_status;
    }
    stream->recordSchedulerEnqueueTime(autil::TimeUtility::currentTimeInMicroSeconds());
    {
        std::lock_guard<std::mutex> lock(lock_);
        waiting_streams_.emplace_back(stream);
        schedule_trigger_ = true;
    }
    cond_.notify_all();
    return absl::OkStatus();
}

std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
FIFOSchedulerBase::enqueueGroup(const vector<GenerateStreamPtr>& streams) {
    RTP_LLM_PROFILE_FUNCTION();
    if (hasMixedExecutionModes(streams)) {
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::INVALID_PARAMS, kMixedForceBatchGroupError);
            }
        }
        return {std::vector<bool>(streams.size(), false), streams};
    }

    std::vector<bool> enqueue_successes;
    enqueue_successes.reserve(streams.size());
    std::vector<GenerateStreamPtr> valid_streams;
    valid_streams.reserve(streams.size());
    for (const auto& stream : streams) {
        const bool success = checkInputLength(stream) && checkChunkedPrefillRequest(stream).ok();
        enqueue_successes.push_back(success);
        if (success) {
            valid_streams.push_back(stream);
        }
    }
    if (!valid_streams.empty()) {
        const auto enqueue_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        for (auto& stream : valid_streams) {
            stream->recordSchedulerEnqueueTime(enqueue_time_us);
        }
        std::lock_guard<std::mutex> lock(lock_);
        waiting_streams_.insert(waiting_streams_.end(), valid_streams.begin(), valid_streams.end());
        schedule_trigger_ = true;
    }
    cond_.notify_all();
    return {std::move(enqueue_successes), streams};
}

std::list<GenerateStreamPtr> FIFOSchedulerBase::selectPrefillPrefix(std::list<GenerateStreamPtr>& active_streams) {
    const int64_t prefill_chunk_budget = effectivePrefillChunkSize();
    if (prefill_chunk_budget <= 0) {
        return active_streams;
    }
    const int64_t permanent_budget = std::max(prefill_chunk_size_, prefill_chunk_budget);

    struct PrefillCandidate { GenerateStreamPtr stream; int64_t rows = 0, reuse = 0, remaining = 0, block_size = 0; bool selected = false; };
    const auto finish_invalid_stream = [&active_streams](auto it, ErrorCode error_code, const std::string& reason) {
        (*it)->reportError(error_code, "[chunked_prefill] scheduler rejects stream[" + std::to_string((*it)->streamId()) + "]: " + reason);
        (*it)->moveToNext(); return active_streams.erase(it);
    };
    std::vector<PrefillCandidate> candidates; candidates.reserve(active_streams.size());
    for (auto it = active_streams.begin(); it != active_streams.end();) {
        const auto& stream = *it; stream->checkTimeoutAndHasError();
        if (stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone)) { stream->moveToNext(); it = active_streams.erase(it); continue; }
        const int64_t rows = stream->currentBatchSize(), reuse = stream->reuseLength();
        const int64_t remaining = static_cast<int64_t>(stream->seqLength()) - reuse, block_size = stream->seqSizePerBlock();
        if (remaining <= 0 || block_size <= 0 || reuse < 0 || reuse % block_size != 0) {
            it = finish_invalid_stream(it, ErrorCode::EXECUTION_EXCEPTION, "invalid chunk window (rows=" + std::to_string(rows) + ", reuse="
                + std::to_string(reuse) + ", remaining=" + std::to_string(remaining) + ", block_size=" + std::to_string(block_size) + ")");
            continue;
        }
        if (computeMaterializedChunkGrant(stream, permanent_budget, rows, reuse, remaining, block_size, true) <= 0) {
            it = finish_invalid_stream(
                it,
                ErrorCode::INVALID_PARAMS,
                "full prefill budget cannot produce a positive aligned grant (configured_budget="
                    + std::to_string(prefill_chunk_size_) + ", effective_budget=" + std::to_string(prefill_chunk_budget)
                    + ", rows=" + std::to_string(rows) + ", block_size=" + std::to_string(block_size)
                    + ", remaining=" + std::to_string(remaining)
                    + "); increase prefill_chunk_size, reduce num_return_sequences, or disable --adaptive_prefill_chunk_size");
            continue;
        }
        if (computeMaterializedChunkGrant(stream, prefill_chunk_budget, rows, reuse, remaining, block_size, true) <= 0) {
            // With no decode streams the adaptive budget is already at its maximum and cannot grow later,
            // so deferring would wait silently forever; reject deterministically instead.
            if (&active_streams != &running_streams_ && running_streams_.empty()) {
                it = finish_invalid_stream(
                    it,
                    ErrorCode::INVALID_PARAMS,
                    "effective prefill budget cannot produce a positive aligned grant while idle (configured_budget="
                        + std::to_string(prefill_chunk_size_) + ", effective_budget=" + std::to_string(prefill_chunk_budget)
                        + ", rows=" + std::to_string(rows) + ", block_size=" + std::to_string(block_size)
                        + ", remaining=" + std::to_string(remaining)
                        + "); increase prefill_chunk_size, increase max_batch_tokens_size, reduce num_return_sequences, or disable --adaptive_prefill_chunk_size");
                continue;
            }
            ++it;
            continue;
        }
        candidates.push_back(PrefillCandidate{stream, rows, reuse, remaining, block_size, false}); ++it;
    }

    if (candidates.empty()) return {};
    constexpr int64_t kMaxPrefillPromotionDeferRounds = 1;
    int64_t budget_left = prefill_chunk_budget;
    std::list<GenerateStreamPtr> selected;
    bool blocker_seen = false, any_promoted = false;
    size_t last_promoted_idx = 0;

    auto admit = [&](auto& c, int64_t grant) {
        c.stream->setChunkSize(static_cast<int>(grant));
        selected.push_back(c.stream);
        c.selected = true;
        budget_left -= grant * c.rows;
    };
    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        auto& c = candidates[idx];
        const int64_t grant = computeMaterializedChunkGrant(c.stream, budget_left, c.rows, c.reuse, c.remaining, c.block_size, false);
        if (!blocker_seen) {
            if (grant == c.remaining) { admit(c, grant); if (budget_left <= 0) break; }
            else { blocker_seen = true; if (c.stream->prefillDeferRounds() >= kMaxPrefillPromotionDeferRounds) break; }
            continue;
        }
        if (c.reuse > 0 && c.remaining <= 2 * c.block_size && grant == c.remaining) {
            admit(c, grant); any_promoted = true; last_promoted_idx = idx;
            if (budget_left <= 0) break;
        }
    }
    if (budget_left > 0) {
        for (auto& c : candidates) {
            if (c.selected) continue;
            const int64_t grant = computeMaterializedChunkGrant(
                c.stream, budget_left, c.rows, c.reuse, c.remaining, c.block_size, selected.empty() && budget_left == prefill_chunk_budget);
            if (grant <= 0) break;
            admit(c, grant);
            if (grant < c.remaining || budget_left <= 0) break;
        }
    }
    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        if (candidates[idx].selected) candidates[idx].stream->resetPrefillDeferRounds();
        else if (any_promoted && idx < last_promoted_idx) candidates[idx].stream->incPrefillDeferRounds();
    }
    return selected;
}

size_t FIFOSchedulerBase::evaluateAndUpdateStreams(list<GenerateStreamPtr>&                   streams,
                                                   const std::unordered_set<GenerateStream*>* admitted_streams) {
    RTP_LLM_PROFILE_FUNCTION();
    size_t moved_count = 0;
    for (auto it = streams.begin(); it != streams.end();) {
        // Persistent CanRun/LoadInitiated events do not imply admission in this round.
        // Non-admitted streams still need timeout maintenance, but only errors may advance to cleanup.
        if (admitted_streams && admitted_streams->find(it->get()) == admitted_streams->end()
            && !(*it)->checkTimeoutAndHasError()) {
            ++it;
            continue;
        }
        auto state     = (*it)->getStatus();
        auto new_state = (*it)->moveToNext();
        if (new_state != state) {
            if (state == StreamState::LOADING_CACHE && new_state == StreamState::WAITING) {
                (*it)->clearCanRun();
            }
            addStreamToNewState(*it, new_state);
            it = streams.erase(it);
            ++moved_count;
        } else {
            it++;
        }
    }
    return moved_count;
}

std::unordered_set<GenerateStream*> FIFOSchedulerBase::evaluateWaitingStreams(list<GenerateStreamPtr>& waiting_streams,
                                                                              bool include_running_mode) {
    RTP_LLM_PROFILE_FUNCTION();
    list<GenerateStreamPtr>             admitted_streams;
    std::unordered_set<GenerateStream*> admitted_stream_ptrs;
    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;
    if (!waiting_streams.empty()) {
        auto oldest_enqueue_time_us =
            (*std::min_element(waiting_streams.begin(), waiting_streams.end(), [](const auto& lhs, const auto& rhs) {
                return lhs->schedulerEnqueueTimeUs() < rhs->schedulerEnqueueTimeUs();
            }))->schedulerEnqueueTimeUs();
        last_waiting_oldest_age_us_ =
            std::max<int64_t>(0, autil::TimeUtility::currentTimeInMicroSeconds() - oldest_enqueue_time_us);
    }
    const size_t inited_kv_streams         = max_inited_kv_cache_streams_ > 0 ? countInitedKVCacheStreams() : 0;
    size_t       admitted_new_init_streams = 0;

    GenerateStreamPtr scheduling_stream;
    // Existing streams that will be returned this round define its execution mode. PDFusion prefill
    // rounds exclude held running decodes; new_streams_ remains relevant for state-machine promotions.
    const auto set_scheduling_type = [&](const std::list<GenerateStreamPtr>& streams) {
        if (!scheduling_stream && !streams.empty()) {
            scheduling_stream = streams.front();
        }
    };
    if (include_running_mode) {
        set_scheduling_type(running_streams_);
    }
    set_scheduling_type(new_streams_);
    for (auto it = waiting_streams.begin(); it != waiting_streams.end();) {
        auto& stream = *it;

        if (scheduling_stream && !areStreamsBatchCompatible(scheduling_stream, stream)) {
            ++it;
            continue;
        }

        const bool already_inited_kv = stream->curBlocksNum() > 0;
        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + admitted_new_init_streams >= max_inited_kv_cache_streams_) {
            ++it;
            continue;
        }

        // PD decode streams may already carry CanRun before FIFO admission.
        // Capacity checks must still run for the current scheduling round.
        if (!stream->hasError() && evaluateRunningMemory(admitted_streams, stream)) {
            if (!stream->hasEvent(StreamEvents::CanRun)) {
                stream->reportEvent(StreamEvents::CanRun);
            }
            admitted_streams.push_back(stream);
            admitted_stream_ptrs.insert(stream.get());
            if (!scheduling_stream) {
                scheduling_stream = stream;
            }
            if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv) {
                ++admitted_new_init_streams;
            }
        }
        it++;
    }

    for (const auto& stream : admitted_streams) {
        if (stream->isContextStream()) {
            ++last_admitted_context_batch_size_;
            last_admitted_context_token_size_ += stream->contextLength();
        }
    }

    evaluateAndUpdateStreams(waiting_streams, &admitted_stream_ptrs);
    return admitted_stream_ptrs;
}

size_t FIFOSchedulerBase::countInitedKVCacheStreams() const {
    const auto count_inited = [](const list<GenerateStreamPtr>& streams) {
        size_t count = 0;
        for (const auto& stream : streams) {
            if (stream && stream->curBlocksNum() > 0) {
                ++count;
            }
        }
        return count;
    };
    return count_inited(waiting_streams_) + count_inited(loading_cache_streams_) + count_inited(running_streams_)
           + extraInitedKVCacheStreams();
}

void FIFOSchedulerBase::addStreamToNewState(const GenerateStreamPtr& stream, StreamState new_state) {
    switch (new_state) {
        case StreamState::WAITING:
            waiting_streams_.push_back(stream);
            break;
        case StreamState::LOADING_CACHE:
            loading_cache_streams_.push_back(stream);
            break;
        case StreamState::RUNNING:
            onRunningStream(stream);
            new_streams_.push_back(stream);
            break;
        case StreamState::FINISHED:
            break;
        default:
            RTP_LLM_LOG_ERROR("Unknown state: %d for stream [%ld]", static_cast<int>(new_state), stream->streamId());
            break;
    }
}

int64_t FIFOSchedulerBase::waitingStreamsSize() {
    std::lock_guard<mutex> lock(lock_);
    return waiting_streams_.size();
}

int64_t FIFOSchedulerBase::runningStreamsSize() {
    std::lock_guard<mutex> lock(lock_);
    return running_streams_.size();
}

int64_t FIFOSchedulerBase::onflightStreams() {
    std::lock_guard<mutex> lock(lock_);
    return waiting_streams_.size() + loading_cache_streams_.size() + running_streams_.size() + extraOnflightStreams();
}

void FIFOSchedulerBase::appendTaskInfos(std::vector<EngineScheduleInfo::TaskInfo>& task_list,
                                        const std::list<GenerateStreamPtr>&         streams) const {
    const int64_t now_us = autil::TimeUtility::currentTimeInMicroSeconds();
    for (const auto& stream : streams) {
        if (!stream || stream->getStatus() == StreamState::FINISHED) continue;
        const auto state = stream->getStatus(); const auto time_info = stream->getTimeInfo();
        EngineScheduleInfo::TaskInfo task_info{};
        task_info.request_id = stream->streamId(); task_info.prefix_length = stream->initialReuseLength();
        task_info.input_length = stream->inputLength(); task_info.iterate_count = stream->iterCount(); task_info.batch_id = stream->groupId();
        if (state == StreamState::RUNNING) {
            task_info.phase = TaskPhase::RUNNING;
            const int64_t orig_us = time_info.begin_time_us > 0 ? time_info.begin_time_us : stream->schedulerEnqueueTimeUs();
            if (time_info.begin_time_us > 0 && time_info.wait_time_us > 0) task_info.waiting_time_ms = time_info.wait_time_us / 1000;
            else if (orig_us > 0 && time_info.running_started_time_us > orig_us) task_info.waiting_time_ms = (time_info.running_started_time_us - orig_us) / 1000;
        } else {
            task_info.phase = (state == StreamState::LOADING_CACHE || stream->curBlocksNum() > 0) ? TaskPhase::KV_ALLOCATED : TaskPhase::RECEIVED;
            const int64_t orig_us = time_info.begin_time_us > 0 ? time_info.begin_time_us : stream->schedulerEnqueueTimeUs();
            if (orig_us > 0) task_info.waiting_time_ms = std::max<int64_t>(0, (now_us - orig_us) / 1000);
        }
        task_list.emplace_back(task_info);
    }
}

std::vector<EngineScheduleInfo::TaskInfo> FIFOSchedulerBase::waitingTaskList() {
    std::lock_guard<mutex> lock(lock_);
    waiting_task_list_.clear();
    waiting_task_list_.reserve(waiting_streams_.size());
    appendTaskInfos(waiting_task_list_, waiting_streams_);
    return waiting_task_list_;
}

std::vector<EngineScheduleInfo::TaskInfo> FIFOSchedulerBase::runningTaskList() {
    std::lock_guard<mutex> lock(lock_);
    running_task_list_.clear();
    running_task_list_.reserve(running_streams_.size() + loading_cache_streams_.size() + waiting_streams_.size());
    appendTaskInfos(running_task_list_, running_streams_);
    appendExtraRunningTaskList(running_task_list_);
    appendTaskInfos(running_task_list_, loading_cache_streams_);
    appendTaskInfos(running_task_list_, waiting_streams_);
    return running_task_list_;
}

void FIFOSchedulerBase::reportMetrics() {
    if (metrics_reporter_) {
        RtpLLMSchedulerMetricsCollector collector;
        collector.wait_stream_size            = waiting_streams_.size();
        collector.running_stream_size         = running_streams_.size();
        collector.loading_cache_stream_size   = loading_cache_streams_.size();
        collector.admitted_context_batch_size = last_admitted_context_batch_size_;
        collector.admitted_context_token_size = last_admitted_context_token_size_;
        collector.waiting_oldest_age_us       = last_waiting_oldest_age_us_;
        fillExtraMetrics(collector);
        metrics_reporter_->report<RtpLLMSchedulerMetrics, RtpLLMSchedulerMetricsCollector>(nullptr, &collector);
    }
}

}  // namespace rtp_llm
