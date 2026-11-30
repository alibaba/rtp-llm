#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/utils/HashUtil.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

using namespace std;
namespace rtp_llm {

namespace {
constexpr auto kNoProgressScheduleGap = std::chrono::milliseconds(1);

int remainingKVAllocationSteps(const GenerateStreamPtr& stream) {
    /** Estimate until scheduling stops; the final generated token needs no subsequent KV allocation. */
    return std::max(0, static_cast<int>(stream->nextStepSeqLengthLimit()) - stream->seqLength() - 1);
}

int64_t estimateNeedBlocks(const GenerateStreamPtr& stream, int decode_step) {
    return std::max(stream->estimatePeakNeedBlocks(decode_step), 0);
}

int64_t estimateInitialNeedBlocks(const GenerateStreamPtr& stream) {
    return std::max(stream->estimateInitialNeedBlocks(), 0);
}

bool isAdmittedWaitingStream(const GenerateStreamPtr& stream) {
    // Cache completion clears CanRun for fresh admission, not the existing KV ownership.
    return stream->hasEvent(StreamEvents::LoadInitiated);
}

// Parse the decode_prefill_ratio string into the internal signed cadence step.
//   "0"   (prefill-first) -> 0
//   "N"   (N>=1) -> N    (1 prefill : N decode)
//   "1/X" (X>=1) -> -X   (X prefill : 1 decode)
//   invalid      -> 1    (alternation), with a warning
int64_t parseDecodePrefillRatio(const std::string& ratio) {
    try {
        auto slash = ratio.find('/');
        if (slash == std::string::npos) {
            size_t  pos = 0;
            int64_t n   = std::stoll(ratio, &pos);
            if (pos == ratio.size() && n >= 0) {
                return n;
            }
        } else if (ratio.substr(0, slash) == "1") {
            const std::string den = ratio.substr(slash + 1);
            size_t            pos = 0;
            int64_t           x   = std::stoll(den, &pos);
            if (pos == den.size() && x >= 1) {
                return -x;
            }
        }
    } catch (const std::exception&) {
        // fall through to warning + default
    }
    RTP_LLM_LOG_WARNING("invalid decode_prefill_ratio '%s', falling back to '1' (alternation)", ratio.c_str());
    return 1;
}
}  // namespace

namespace {

struct AdmissionStreamInfo {
    GenerateStreamPtr         stream;
    int                       remaining_kv_steps;
    std::vector<CacheKeyType> safe_matched_keys;
    int64_t                   reusable_blocks_per_key = 0;
};

struct AdmissionPeak {
    int     decode_step = 0;
    int64_t need_blocks = 0;
};

bool longerLifetimeFirst(const AdmissionStreamInfo& lhs, const AdmissionStreamInfo& rhs) {
    return lhs.remaining_kv_steps > rhs.remaining_kv_steps;
}

AdmissionPeak estimateApproximatePeak(const std::vector<AdmissionStreamInfo>& streams,
                                      const std::unordered_set<CacheKeyType>& already_pinned_keys,
                                      const std::string&                      pool_tag = {}) {
    AdmissionPeak peak;
    int64_t       peak_tokens        = -1;
    int64_t       active_base_tokens = 0;
    int64_t       active_batch_size  = 0;

    // Streams are ordered by lifetime. At each distinct lifetime, the prefix visited so far is exactly
    // the set still alive at that decode step, so the aggregate logical-token peak is found in one sweep.
    for (size_t begin = 0; begin < streams.size();) {
        const int decode_step = streams[begin].remaining_kv_steps;
        size_t    end         = begin;
        while (end < streams.size() && streams[end].remaining_kv_steps == decode_step) {
            const auto&   stream     = streams[end].stream;
            const int64_t batch_size = std::max(stream->maxBatchSize(), 1);
            active_base_tokens += batch_size * stream->seqLength();
            active_batch_size += batch_size;
            ++end;
        }
        const int64_t active_tokens = active_base_tokens + active_batch_size * decode_step;
        if (active_tokens > peak_tokens) {
            peak_tokens      = active_tokens;
            peak.decode_step = decode_step;
        }
        begin = end;
    }

    // This is deliberately a best-effort KV admission filter, not a lifecycle capacity guarantee. Before this
    // optimization, PDFusion admitted every candidate that passed the existing batch/token limits, and an
    // allocator-side MALLOC_FAILED was an allowed product outcome. This heuristic only rejects a subset of those
    // candidates, reducing allocation failures without changing the existing failure semantics; it may still
    // underestimate the actual physical-block peak and over-admit work.
    //
    // Summing each stream's independent peak is O(N) to compute, but treats non-coincident peaks as simultaneous and
    // substantially under-admits work, reducing batching concurrency and throughput. Tracking every stream lifetime
    // and KV-group allocation/release boundary would avoid that conservatism, but adds disproportionate implementation
    // complexity and scheduler-lock latency. This performance-oriented scheduler therefore evaluates physical blocks
    // only at the logical-token peak.
    //
    // Deduplicate shared device-cached prefix keys across streams alive at peak.decode_step so a shared
    // evictable prefix is charged at most once, while prefixes already pinned before this round add 0.
    std::unordered_set<CacheKeyType> counted_unpinned_prefix_keys;
    for (const auto& stream_info : streams) {
        if (stream_info.remaining_kv_steps < peak.decode_step) {
            break;
        }
        int64_t stream_blocks =
            pool_tag.empty() ?
                estimateNeedBlocks(stream_info.stream, peak.decode_step) :
                std::max(stream_info.stream->estimatePeakNeedBlocks(peak.decode_step, pool_tag), 0);
        if (pool_tag.empty() && !stream_info.safe_matched_keys.empty() && stream_info.reusable_blocks_per_key > 0) {
            const int64_t max_discount  = estimateInitialNeedBlocks(stream_info.stream);
            int64_t       discount_keys = 0;
            for (const auto key : stream_info.safe_matched_keys) {
                if (already_pinned_keys.count(key) > 0 || !counted_unpinned_prefix_keys.insert(key).second) {
                    ++discount_keys;
                }
            }
            const int64_t discount =
                std::min<int64_t>(max_discount, discount_keys * stream_info.reusable_blocks_per_key);
            stream_blocks = std::max<int64_t>(0, stream_blocks - discount);
        }
        peak.need_blocks += stream_blocks;
    }
    return peak;
}

AdmissionPeak estimateApproximatePeak(const std::vector<AdmissionStreamInfo>& streams, const std::string& pool_tag) {
    static const std::unordered_set<CacheKeyType> kEmptyKeys;
    return estimateApproximatePeak(streams, kEmptyKeys, pool_tag);
}

}  // namespace

struct PDFusionRatioScheduler::AdmissionPeakState {
    std::vector<AdmissionStreamInfo> streams;
    AdmissionPeak                    peak;
    int64_t                          initial_need_blocks           = 0;
    int64_t                          new_uncached_blocks_committed = 0;
    int64_t                          free_blocks                   = 0;
    int64_t                          reusable_full_blocks_per_key  = 0;
    std::unordered_set<CacheKeyType> already_pinned_keys;
    std::unordered_set<CacheKeyType> round_claimed_keys;
};

PDFusionRatioScheduler::PDFusionRatioScheduler(const RuntimeConfig&                   runtime_config,
                                               const ModelConfig&                     model_config,
                                               const PDSepConfig&                     pd_sep_config,
                                               const ParallelismConfig&               parallelism_config,
                                               const std::shared_ptr<KVCacheManager>& cache_manager,
                                               const kmonitor::MetricsReporterPtr     metrics_reporter,
                                               const int                              max_score_len):
    FIFOSchedulerBase(runtime_config,
                      model_config,
                      pd_sep_config,
                      parallelism_config,
                      cache_manager,
                      metrics_reporter),
    max_context_batch_size_(runtime_config.fifo_scheduler_config.max_context_batch_size),
    decode_prefill_step_(parseDecodePrefillRatio(runtime_config.fifo_scheduler_config.decode_prefill_ratio)),
    adaptive_prefill_chunk_size_(runtime_config.fifo_scheduler_config.adaptive_prefill_chunk_size),
    decode_since_prefill_(0),
    prefill_since_decode_(0),
    explicit_force_single_prefill_(runtime_config.fifo_scheduler_config.force_single_prefill) {
    RTP_LLM_LOG_INFO(
        "max_generate_batch_size is [%zu], max_context_batch_size is [%ld], max_batch_tokens_size is [%zu]",
        max_generate_batch_size_,
        max_context_batch_size_,
        max_batch_tokens_size_);
    RTP_LLM_LOG_INFO("pdfusion ratio scheduler role_type [%d], decode_prefill_ratio [%s], parsed step [%ld], "
                     "adaptive_prefill_chunk_size [%d], force_single_prefill [%d]",
                     static_cast<int>(pd_sep_config_.role_type),
                     runtime_config.fifo_scheduler_config.decode_prefill_ratio.c_str(),
                     decode_prefill_step_,
                     static_cast<int>(adaptive_prefill_chunk_size_),
                     static_cast<int>(explicit_force_single_prefill_));
}

PDFusionRatioScheduler::~PDFusionRatioScheduler() {
    (void)stop();
    RTP_LLM_LOG_INFO("destory PDFusionRatioScheduler");
}

bool PDFusionRatioScheduler::evaluateRunningMemory(const list<GenerateStreamPtr>& streams,
                                                   const GenerateStreamPtr&       new_stream) {
    RTP_LLM_PROFILE_FUNCTION();
    if (!new_stream->isContextStream()) {
        return false;
    }
    // Deterministic batched mode (force_single_prefill): admit at most one
    // stream per prefill round so the batch-total M always equals the admitted
    // request's own context length, keeping cuBLASLt heuristics traffic-
    // independent. Only the explicit flag applies here — unlike the FIFO
    // path, main's PDFusion scheduler had no prefill-CP single-prefill gate,
    // and cp_force_single_prefill (default true) must not silently change
    // PDFUSION+prefill-CP batching.
    if (explicit_force_single_prefill_ && (!streams.empty() || !new_streams_.empty())) {
        return false;
    }
    // The peak state is built once per prefill round and updated after every successful admission,
    // so its stream count covers both existing in-flight work and candidates admitted in this round.
    if (!admission_peak_state_) {
        buildAdmissionPeakState();
    }
    // Completed loads are already in the peak snapshot. They still need this round's mode/token
    // admission, but counting their batch/KV cost again can prevent them from ever releasing KV.
    const bool already_in_peak   = isAdmittedWaitingStream(new_stream);
    const auto in_flight_streams = admission_peak_state_->streams.size();
    if (!already_in_peak && in_flight_streams + 1 > max_generate_batch_size_) {
        return false;
    }

    const size_t active_batch_size = streams.size() + new_streams_.size();
    if (max_context_batch_size_ > 0 && active_batch_size + 1 > static_cast<size_t>(max_context_batch_size_)) {
        return false;
    }

    size_t max_token_size = static_cast<size_t>(new_stream->contextLength());
    if (active_batch_size == 0 && max_token_size < max_seq_len_) {
        return already_in_peak || tryAdmitKVForPrefill(new_stream);
    }
    for (const auto& stream : streams) {
        max_token_size = std::max(max_token_size, static_cast<size_t>(stream->contextLength()));
    }
    for (const auto& stream : new_streams_) {
        max_token_size = std::max(max_token_size, static_cast<size_t>(stream->contextLength()));
    }
    return max_token_size * (active_batch_size + 1) < max_batch_tokens_size_
           && (already_in_peak || tryAdmitKVForPrefill(new_stream));
}

bool PDFusionRatioScheduler::waitPredicate() {
    return stop_ || schedule_trigger_ || !waiting_streams_.empty() || !loading_cache_streams_.empty()
           || !running_streams_.empty() || !pending_decode_streams_.empty() || !new_streams_.empty();
}

absl::StatusOr<ScheduleOutput> PDFusionRatioScheduler::schedule() {
    unique_lock<mutex> lock(lock_);
    if (need_fill_fake_stream_) {
        cond_.wait_for(lock, std::chrono::milliseconds(10), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    schedule_trigger_ = false;

    bool made_progress = false;
    made_progress |= evaluateAndUpdateStreams(loading_cache_streams_) > 0;
    made_progress |= refreshAndReapTerminalStreams(waiting_streams_);
    if (has_unclassified_prefill_batch_) {
        made_progress |= classifyActivePrefillBatch();
    } else {
        made_progress |= refreshAndReapTerminalStreams(new_streams_);
    }
    made_progress |= refreshAndReapTerminalStreams(running_streams_);
    made_progress |= refreshAndReapTerminalStreams(pending_decode_streams_);

    const RoundType round = chooseRound();

    if (round == RoundType::PREFILL) {
        // Make committed history genuinely available before building the
        // forecast and reading capacity; never admit against estimated credit.
        for (const auto& stream : running_streams_) {
            stream->drainLinearHistoryForAdmission();
        }
        for (const auto& stream : pending_decode_streams_) {
            stream->drainLinearHistoryForAdmission();
        }
        // Evaluate waiting streams even when new_streams_ still holds active chunked prefills so
        // newly arrived small/cached requests (or completed async loads) can be admitted and
        // batch-packed/promoted by selectPrefillPrefix without starving behind all remaining chunks.
        // Keep new_streams_ empty gate when explicit_force_single_prefill_ enforces one prefill stream.
        if (!waiting_streams_.empty() && (!explicit_force_single_prefill_ || new_streams_.empty())) {
            const size_t prev_waiting_size = waiting_streams_.size();
            // Deterministic single-prefill rounds starve without this: see
            // prioritizeBlockHoldingWaitingStreams.
            if (explicit_force_single_prefill_) {
                prioritizeBlockHoldingWaitingStreams();
            }
            // Build once for this in-flight snapshot, then update for accepted candidates.
            admission_peak_state_.reset();
            const auto admitted_streams = evaluateWaitingStreams(waiting_streams_, /*include_running_mode=*/false);
            admission_peak_state_.reset();
            made_progress |= evaluateAndUpdateStreams(waiting_streams_, &admitted_streams) > 0;
            if (waiting_streams_.size() < prev_waiting_size) {
                schedule_trigger_ = true;
                made_progress     = true;
            }
        }
        if (!new_streams_.empty()) {
            const size_t active_size_before = new_streams_.size();
            auto         prefill_batch      = selectPrefillPrefix(new_streams_);
            made_progress |= new_streams_.size() < active_size_before;
            if (!prefill_batch.empty()) {
                last_dispatched_prefill_streams_.clear();
                for (const auto& stream : prefill_batch) {
                    last_dispatched_prefill_streams_.insert(stream.get());
                }
                has_unclassified_prefill_batch_ = true;
                decode_since_prefill_          = 0;
                prefill_since_decode_ += 1;
                reportMetrics();
                last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
                return ScheduleOutput{std::move(prefill_batch)};
            }
        }
    }

    made_progress |= evaluateAndUpdateStreams(running_streams_) > 0;
    made_progress |= promotePendingDecodeStreams();
    if (!running_streams_.empty()) {
        decode_since_prefill_ += 1;
        prefill_since_decode_ = 0;
    }
    if (!new_streams_.empty() || (made_progress && (!pending_decode_streams_.empty() || !waiting_streams_.empty()))) {
        schedule_trigger_ = true;
    }
    if (running_streams_.empty() && !made_progress && (!waiting_streams_.empty() || !pending_decode_streams_.empty())) {
        cond_.wait_for(lock, kNoProgressScheduleGap, [this] {
            return stop_ || schedule_trigger_ || !loading_cache_streams_.empty() || !running_streams_.empty()
                   || !new_streams_.empty();
        });
    }

    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    return ScheduleOutput{running_streams_};
}

void PDFusionRatioScheduler::prioritizeBlockHoldingWaitingStreams() {
    // Under force_single_prefill the waiting queue is scanned in FIFO order and the
    // gate admits at most one candidate per prefill round. A fresh candidate whose
    // per-group KV malloc fails retryably stays at the queue head: it re-passes the
    // gate every round and re-occupies the single slot, while a block-holding
    // candidate behind it (load initiated, KV owned) is rejected by the same gate
    // forever — it never runs and never releases exactly the blocks the fresh
    // candidate is waiting for, so prefill admission stalls. Evaluating block-holding
    // candidates first gives the slot to the stream that can actually release KV;
    // the unchanged gate then ends the round's admission after that single stream,
    // preserving the one-prefill-per-round batching the flag asks for.
    std::list<GenerateStreamPtr> block_holding;
    for (auto it = waiting_streams_.begin(); it != waiting_streams_.end();) {
        if (isAdmittedWaitingStream(*it)) {
            block_holding.splice(block_holding.end(), waiting_streams_, it++);
        } else {
            ++it;
        }
    }
    waiting_streams_.splice(waiting_streams_.begin(), block_holding);
}

int64_t PDFusionRatioScheduler::effectivePrefillChunkSize() const {
    if (prefill_chunk_size_ <= 0 || !adaptive_prefill_chunk_size_) {
        return prefill_chunk_size_;
    }

    const size_t b_dec = running_streams_.size();
    int64_t      cap   = prefill_chunk_size_;
    if (b_dec == 0) {
        cap = std::max<int64_t>(prefill_chunk_size_, 32768);
        if (max_batch_tokens_size_ > 0) {
            cap = std::min<int64_t>(cap, static_cast<int64_t>(max_batch_tokens_size_));
        }
        if (max_generate_batch_size_ > 0 && max_seq_len_ > 0
            && max_seq_len_ <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) / max_generate_batch_size_) {
            const int64_t batch_seq_cap = static_cast<int64_t>(max_generate_batch_size_ * max_seq_len_);
            if (batch_seq_cap > 0) {
                cap = std::min<int64_t>(cap, batch_seq_cap);
            }
        }
    } else if (b_dec <= 3) {
        cap = std::min<int64_t>(prefill_chunk_size_, 8192);
    } else if (b_dec <= 7) {
        cap = std::min<int64_t>(prefill_chunk_size_, 4096);
    } else {
        cap = std::min<int64_t>(prefill_chunk_size_, 2048);
    }

    const int64_t block_size =
        cache_manager_ ? static_cast<int64_t>(cache_manager_->cacheConfig().seq_size_per_block) : 0;
    int64_t align_unit = block_size;
    if (cache_manager_ && cache_manager_->initialized() && block_size > 0) {
        const auto& cache_config = cache_manager_->cacheConfig();
        if (cache_config.linear_cache_checkpoint_stride > 1) {
            for (const auto& group : cache_config.groups()) {
                if (group.policy.group_type == CacheGroupType::LINEAR && group.policy.enable_prefix_reuse
                    && !group.policy.shared_chunk_state) {
                    align_unit = std::max<int64_t>(
                        align_unit,
                        static_cast<int64_t>(group.seqSizePerBlock())
                            * static_cast<int64_t>(cache_config.linear_cache_checkpoint_stride));
                }
            }
        }
    }
    if (align_unit > block_size && cap < align_unit) {
        cap = std::min<int64_t>(prefill_chunk_size_, align_unit);
        if (max_batch_tokens_size_ > 0) {
            cap = std::min<int64_t>(cap, static_cast<int64_t>(max_batch_tokens_size_));
        }
    }
    const int64_t effective_align = (align_unit > 0 && cap >= align_unit) ? align_unit : block_size;
    if (effective_align > 0) {
        const int64_t aligned = (cap / effective_align) * effective_align;
        if (aligned > 0) {
            cap = aligned;
        } else {
            const bool budget_allows_block =
                max_batch_tokens_size_ == 0 || static_cast<int64_t>(max_batch_tokens_size_) >= effective_align;
            if (prefill_chunk_size_ >= effective_align && budget_allows_block) {
                cap = effective_align;
            }
        }
    }
    return std::max<int64_t>(cap, 1);
}

int64_t PDFusionRatioScheduler::effectiveDecodePrefillStep() const {
    if (adaptive_prefill_chunk_size_ && prefill_chunk_size_ > 0 && running_streams_.size() >= 8
        && decode_prefill_step_ != 0) {
        return std::max<int64_t>(decode_prefill_step_, 4);
    }
    return decode_prefill_step_;
}
PDFusionRatioScheduler::RoundType PDFusionRatioScheduler::chooseRound() {
    if (new_streams_.empty() && waiting_streams_.empty()) {
        return RoundType::DECODE;
    }
    if (running_streams_.empty() && pending_decode_streams_.empty()) {
        return RoundType::PREFILL;
    }
    const int64_t step = effectiveDecodePrefillStep();
    if (step == 0) {
        return RoundType::PREFILL;
    }
    if (step >= 1) {
        return decode_since_prefill_ >= step ? RoundType::PREFILL : RoundType::DECODE;
    }
    const int64_t m = -step;
    return prefill_since_decode_ < m ? RoundType::PREFILL : RoundType::DECODE;
}

void PDFusionRatioScheduler::buildAdmissionPeakState() {
    auto state = std::make_unique<AdmissionPeakState>();
    state->streams.reserve(loading_cache_streams_.size() + running_streams_.size() + pending_decode_streams_.size()
                           + new_streams_.size() + waiting_streams_.size());
    int block_size = 0;
    if (cache_manager_ && cache_manager_->initialized()) {
        const auto& cache_config = cache_manager_->cacheConfig();
        const auto  block_tree   = cache_manager_->blockTreeCache();
        const auto  cp_mapper    = cache_manager_->cpSlotMapper();
        block_size               = cache_config.seq_size_per_block;
        if (block_tree && block_tree->isDeviceCacheEnabled() && !block_tree->isDiskCacheEnabled()
            && !block_tree->isRemoteCacheEnabled() && (!cp_mapper || !cp_mapper->isSharded())
            && pd_sep_config_.role_type != RoleType::DECODE && block_size > 0) {
            int64_t full_blocks_per_key = 0;
            for (const auto& group : cache_config.groups()) {
                if (group.policy.group_type == CacheGroupType::FULL && group.policy.enable_prefix_reuse
                    && group.policy.explicit_block_num == 0 && group.seqSizePerBlock() == block_size) {
                    ++full_blocks_per_key;
                }
            }
            if (full_blocks_per_key > 0) {
                const auto snapshot = block_tree->getDeviceKeySnapshot(cached_key_version_);
                if (snapshot.version != cached_key_version_) {
                    cached_keys_set_.clear();
                    cached_keys_set_.reserve(snapshot.keys.size());
                    cached_keys_set_.insert(snapshot.keys.begin(), snapshot.keys.end());
                    cached_key_version_ = snapshot.version;
                }
                if (!cached_keys_set_.empty()) {
                    state->reusable_full_blocks_per_key = full_blocks_per_key;
                    int64_t    min_device_free          = static_cast<int64_t>(cache_manager_->freeBlocksNum());
                    const auto pool_snapshots           = block_tree->poolMetrics();
                    bool       has_device_snapshot      = false;
                    int64_t    device_pool_min_free     = std::numeric_limits<int64_t>::max();
                    for (const auto& pool_snapshot : pool_snapshots) {
                        if (pool_snapshot.tier == Tier::DEVICE) {
                            has_device_snapshot = true;
                            device_pool_min_free =
                                std::min(device_pool_min_free, static_cast<int64_t>(pool_snapshot.free_blocks));
                        }
                    }
                    if (has_device_snapshot) {
                        min_device_free = std::min(min_device_free, device_pool_min_free);
                    }
                    state->free_blocks = min_device_free;
                }
            }
        }
    }
    auto append_stream = [&](const GenerateStreamPtr& s) {
        if (s->hasPendingAsyncBookkeeping()) {
            s->waitPendingAsyncBookkeeping();
        }
        state->streams.push_back({s, remainingKVAllocationSteps(s), {}, 0});
        state->initial_need_blocks += estimateInitialNeedBlocks(s);
        if (state->reusable_full_blocks_per_key > 0 && block_size > 0 && s->hasCacheKeys()
            && s->streamCacheResource().reuseCache() && s->streamCacheResource().enableDeviceCache()) {
            const int64_t local_reuse_tokens = std::max<int64_t>(0, s->localReuseLength());
            const size_t  pinned_blocks =
                std::min<size_t>(static_cast<size_t>(local_reuse_tokens / block_size), s->cacheKeys(0).size());
            const auto& keys = s->cacheKeys(0);
            for (size_t i = 0; i < pinned_blocks; ++i) {
                state->already_pinned_keys.insert(keys[i]);
            }
        }
    };
    for (const auto& s : loading_cache_streams_) {
        append_stream(s);
    }
    for (const auto& s : running_streams_) {
        append_stream(s);
    }
    for (const auto& s : pending_decode_streams_) {
        append_stream(s);
    }
    for (const auto& s : new_streams_) {
        append_stream(s);
    }
    for (const auto& s : waiting_streams_) {
        if (isAdmittedWaitingStream(s)) {
            append_stream(s);
        }
    }
    std::sort(state->streams.begin(), state->streams.end(), longerLifetimeFirst);
    state->peak           = estimateApproximatePeak(state->streams, state->already_pinned_keys);
    admission_peak_state_ = std::move(state);
}

bool PDFusionRatioScheduler::tryAddToAdmissionPeakState(const GenerateStreamPtr& new_stream,
                                                        int64_t                  initial_capacity,
                                                        int64_t                  lifecycle_capacity) {
    auto&     state              = *admission_peak_state_;
    const int remaining_kv_steps = remainingKVAllocationSteps(new_stream);
    // Preserve the idle fast path, where the allocator reports an impossible standalone request.
    const bool    enforce_capacity = !state.streams.empty();
    const int64_t raw_initial      = estimateInitialNeedBlocks(new_stream);

    std::vector<CacheKeyType> safe_matched_keys;
    int64_t                   already_accounted_in_safe = 0;
    if (state.reusable_full_blocks_per_key > 0 && !cached_keys_set_.empty() && new_stream->curBlocksNum() == 0
        && new_stream->streamCacheResource().reuseCache() && new_stream->streamCacheResource().enableDeviceCache()) {
        const auto& cache_config = cache_manager_->cacheConfig();
        const auto  tokens       = new_stream->completeTokenIdsPtr();
        if (tokens != nullptr && tokens->batchSize() > 0) {
            const int    seq_len    = tokens->seqLength();
            const int    block_size = cache_config.seq_size_per_block;
            const size_t max_keys   = static_cast<size_t>(cache_config.maxPrefixReuseTokens(seq_len))
                                    / static_cast<size_t>(std::max(1, block_size));
            std::vector<CacheKeyType> matched_keys;
            matched_keys.reserve(max_keys);
            int64_t    rolling_hash = cache_config.cache_key_hash_seed;
            const int* token_ids    = tokens->data(0);
            for (size_t index = 0; index < max_keys; ++index) {
                const int pos = static_cast<int>(index) * block_size;
                rolling_hash  = hashInt64Array(rolling_hash, token_ids + pos, token_ids + pos + block_size);
                const auto identity = tokens->imageCacheIdentity(pos, block_size);
                if (!identity.empty()) {
                    rolling_hash = hashInt64Array(rolling_hash, identity.data(), identity.data() + identity.size());
                }
                if (cached_keys_set_.find(rolling_hash) == cached_keys_set_.end()) {
                    break;
                }
                matched_keys.push_back(rolling_hash);
            }
            while (!matched_keys.empty()
                   && (!tokens->isValidReuseLength(static_cast<int>(matched_keys.size()) * block_size,
                                                   cache_config.cache_min_replay_tokens)
                       || !tokens->isValidReuseLength(static_cast<int>(matched_keys.size()) * block_size))) {
                matched_keys.pop_back();
            }

            size_t newly_pinned_count = 0;
            for (const auto key : matched_keys) {
                if (state.already_pinned_keys.count(key) == 0 && state.round_claimed_keys.count(key) == 0) {
                    ++newly_pinned_count;
                }
            }
            // Device eviction in BlockTreeEvictor is leaf-first on FULL groups. If earlier streams
            // admitted in this round exhaust free_blocks, at most evictions_before_stream tail blocks
            // of an unpinned matched chain can be evicted before this stream runs initKVBlock().
            const int64_t evictions_before_stream =
                std::max<int64_t>(0, state.new_uncached_blocks_committed - state.free_blocks);
            const size_t lost_to_eviction =
                std::min<size_t>(newly_pinned_count, static_cast<size_t>(evictions_before_stream));
            const size_t safe_count = matched_keys.size() - lost_to_eviction;
            safe_matched_keys.assign(matched_keys.begin(), matched_keys.begin() + safe_count);
            for (const auto key : safe_matched_keys) {
                if (state.already_pinned_keys.count(key) > 0 || state.round_claimed_keys.count(key) > 0) {
                    ++already_accounted_in_safe;
                }
            }
        }
    }

    const int64_t safe_reused_blocks = std::min<int64_t>(
        raw_initial, static_cast<int64_t>(safe_matched_keys.size()) * state.reusable_full_blocks_per_key);
    const int64_t uncached_init_delta = raw_initial - safe_reused_blocks;
    const int64_t already_accounted_blocks =
        std::min<int64_t>(safe_reused_blocks, already_accounted_in_safe * state.reusable_full_blocks_per_key);
    const int64_t initial_delta = raw_initial - already_accounted_blocks;

    if (enforce_capacity
        && (state.initial_need_blocks + initial_delta > initial_capacity
            || state.peak.need_blocks > lifecycle_capacity)) {
        return false;
    }

    AdmissionStreamInfo candidate_info{
        new_stream, remaining_kv_steps, std::move(safe_matched_keys), state.reusable_full_blocks_per_key};
    const auto insert_it = std::lower_bound(
        state.streams.begin(), state.streams.end(), candidate_info, longerLifetimeFirst);
    const auto candidate_it   = state.streams.insert(insert_it, std::move(candidate_info));
    auto       candidate_peak = estimateApproximatePeak(state.streams, state.already_pinned_keys);
    // Adding work cannot invalidate a block requirement already sampled before this candidate.
    candidate_peak.need_blocks = std::max(candidate_peak.need_blocks, state.peak.need_blocks);
    if (enforce_capacity && candidate_peak.need_blocks > lifecycle_capacity) {
        state.streams.erase(candidate_it);
        return false;
    }

    state.initial_need_blocks += initial_delta;
    state.new_uncached_blocks_committed += uncached_init_delta;
    state.round_claimed_keys.insert(candidate_it->safe_matched_keys.begin(), candidate_it->safe_matched_keys.end());
    state.peak = candidate_peak;
    return true;
}

bool PDFusionRatioScheduler::tryAddToWeightedAdmissionPeakState(const GenerateStreamPtr& new_stream) {
    auto&                state            = *admission_peak_state_;
    const bool           enforce_capacity = !state.streams.empty();
    const auto           capacities       = cache_manager_->poolCapacities();
    std::vector<int64_t> previous_peaks;
    previous_peaks.reserve(capacities.size());
    for (const auto& capacity : capacities) {
        // Re-read current ownership: earlier admissions in this round may
        // already own blocks, which have also left available_blocks.
        int64_t initial = std::max(new_stream->estimateInitialNeedBlocks(capacity.tag), 0);
        for (const auto& stream : state.streams) {
            initial += std::max(stream.stream->estimateInitialNeedBlocks(capacity.tag), 0);
        }
        const size_t initial_capacity = capacity.available_blocks > capacity.reserve_blocks ?
                                            capacity.available_blocks - capacity.reserve_blocks :
                                            0;
        const auto   previous         = estimateApproximatePeak(state.streams, capacity.tag).need_blocks;
        if (enforce_capacity
            && (initial > static_cast<int64_t>(initial_capacity)
                || previous > static_cast<int64_t>(capacity.available_blocks))) {
            return false;
        }
        previous_peaks.push_back(previous);
    }
    const AdmissionStreamInfo candidate{new_stream, remainingKVAllocationSteps(new_stream)};
    const auto                it = state.streams.insert(
        std::lower_bound(state.streams.begin(), state.streams.end(), candidate, longerLifetimeFirst), candidate);
    for (size_t id = 0; id < capacities.size(); ++id) {
        const auto peak = estimateApproximatePeak(state.streams, capacities[id].tag).need_blocks;
        if (enforce_capacity
            && std::max(previous_peaks[id], peak) > static_cast<int64_t>(capacities[id].available_blocks)) {
            state.streams.erase(it);
            return false;
        }
    }
    return true;
}

bool PDFusionRatioScheduler::tryAdmitKVForPrefill(const GenerateStreamPtr& new_stream) {
    if (!cache_manager_) {
        return false;
    }

    if (!admission_peak_state_) {
        buildAdmissionPeakState();
    }

    const auto& weights = cache_manager_->cacheConfig().pool_block_weights;
    if (std::any_of(weights.begin(), weights.end(), [](const auto& item) { return item.second != 1; })) {
        return tryAddToWeightedAdmissionPeakState(new_stream);
    }

    const size_t available        = cache_manager_->availableBlocksNum();
    const size_t reserved         = cache_manager_->reserveBlocksNum();
    const size_t initial_capacity = (available > reserved) ? (available - reserved) : 0;
    // Grouped requests are best-effort grouping, not all-or-nothing admission. Members are
    // checked individually against batch-size and prefill-token limits before KV admission;
    // KV gating intentionally preserves that behavior.
    return tryAddToAdmissionPeakState(
        new_stream, static_cast<int64_t>(initial_capacity), static_cast<int64_t>(available));
}

bool PDFusionRatioScheduler::classifyActivePrefillBatch() {
    const bool classified = !new_streams_.empty();
    for (auto it = new_streams_.begin(); it != new_streams_.end();) {
        const auto& stream = *it;
        stream->checkTimeoutAndHasError();

        const auto state          = stream->getStatus();
        const bool terminal       = stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone);
        const bool was_dispatched = last_dispatched_prefill_streams_.count(stream.get()) > 0;
        if (state != StreamState::RUNNING || terminal) {
            if (state != StreamState::RUNNING && state != StreamState::FINISHED && !stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "invalid active-prefill stream state");
            }
            stream->moveToNext();
            it = new_streams_.erase(it);
        } else if (!was_dispatched || (stream->chunkedPrefillEnabled() && stream->isContextStream())) {
            ++it;
        } else {
            // A completed non-chunk/final prefill is decode-ready, but must not grow decode KV
            // until a DECODE round actually promotes it. Production dispatch already flips this
            // flag; setting it here also keeps fake/test prefills out of later context batches.
            stream->setIsContextStream(false);
            auto current = it++;
            pending_decode_streams_.splice(pending_decode_streams_.end(), new_streams_, current);
        }
    }
    last_dispatched_prefill_streams_.clear();
    has_unclassified_prefill_batch_ = false;
    return classified;
}

bool PDFusionRatioScheduler::promotePendingDecodeStreams() {
    bool processed = false;
    for (auto it = pending_decode_streams_.begin(); it != pending_decode_streams_.end();) {
        const auto& stream = *it;
        const auto state = stream->getStatus();
        if ((state != StreamState::RUNNING || stream->isContextStream()) && state != StreamState::FINISHED
            && !stream->hasError()) {
            stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "invalid pending-decode stream state");
        }

        if (state == StreamState::RUNNING && !stream->hasError() && !stream->hasEvent(StreamEvents::GenerateDone)
            && !stream->streamCacheResource().reserveLinearReplaySlot()) {
            ++it;
            continue;
        }
        processed            = true;
        const auto new_state = stream->moveToNext();
        if (new_state == StreamState::RUNNING) {
            auto current = it++;
            running_streams_.splice(running_streams_.end(), pending_decode_streams_, current);
        } else {
            if (new_state != StreamState::FINISHED) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "unexpected pending-decode promotion state");
                stream->moveToNext();
            }
            it = pending_decode_streams_.erase(it);
        }
    }
    return processed;
}

int64_t PDFusionRatioScheduler::pendingDecodeStreamsSize() {
    std::lock_guard<mutex> lock(lock_);
    // Preserve the historical test/diagnostic meaning: streams returned by a prefill round but
    // not yet part of running decode, regardless of which classification stage they are in.
    return pending_decode_streams_.size() + new_streams_.size();
}

int64_t PDFusionRatioScheduler::decodeSincePrefillForTest() {
    std::lock_guard<mutex> lock(lock_);
    return decode_since_prefill_;
}

void PDFusionRatioScheduler::cancelExtraStreams() {
    cancelStreams(pending_decode_streams_);
    has_unclassified_prefill_batch_ = false;
    last_dispatched_prefill_streams_.clear();
    cancelStreams(new_streams_);
}

int64_t PDFusionRatioScheduler::extraOnflightStreams() const {
    return pending_decode_streams_.size() + new_streams_.size();
}

size_t PDFusionRatioScheduler::extraInitedKVCacheStreams() const {
    const auto count_inited = [](const std::list<GenerateStreamPtr>& streams) {
        size_t count = 0;
        for (const auto& stream : streams) {
            if (stream && stream->curBlocksNum() > 0) {
                ++count;
            }
        }
        return count;
    };
    return count_inited(pending_decode_streams_) + count_inited(new_streams_);
}

void PDFusionRatioScheduler::fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {
    collector.pending_decode_stream_size = pending_decode_streams_.size();
    collector.decode_since_prefill       = decode_since_prefill_;
}

void PDFusionRatioScheduler::appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const {
    appendTaskInfos(task_list, pending_decode_streams_);
    appendTaskInfos(task_list, new_streams_);
}

}  // namespace rtp_llm
