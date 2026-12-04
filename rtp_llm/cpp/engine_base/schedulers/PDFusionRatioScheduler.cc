#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <string>
#include <type_traits>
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

template <typename T, typename = void>
struct DeviceKeySnapshotHelper { static auto get(T& bt, uint64_t v) { return bt.getKeySnapshot(v); } };
template <typename T>
struct DeviceKeySnapshotHelper<T, std::void_t<decltype(std::declval<T&>().getDeviceKeySnapshot(uint64_t{}))>> {
    static auto get(T& bt, uint64_t v) { return bt.getDeviceKeySnapshot(v); }
};

int remainingKVAllocationSteps(const GenerateStreamPtr& stream) {
    /** Estimate until scheduling stops; the final generated token needs no subsequent KV allocation. */
    return std::max(0, static_cast<int>(stream->nextStepSeqLengthLimit()) - stream->seqLength() - 1);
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
    GenerateStreamPtr stream; int remaining_kv_steps; std::vector<CacheKeyType> safe_matched_keys;
    int64_t reusable_blocks_per_key = 0; int seq_len = 0, common_seq_len = 0, reserve_step = 0, max_batch_size = 1;
};
struct AdmissionPeak { int decode_step = 0; int64_t need_blocks = 0; };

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
            const int64_t batch_size = std::max(streams[end].max_batch_size, 1);
            active_base_tokens += batch_size * streams[end].seq_len;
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

    // Best-effort KV admission filter: evaluate physical blocks at the logical-token peak (not sum of non-coincident peaks).
    std::unordered_set<CacheKeyType> counted;
    for (const auto& si : streams) {
        if (si.remaining_kv_steps < peak.decode_step) break;
        int cl = si.common_seq_len;
        if (si.max_batch_size > 1) { int bsz = std::max(si.stream->seqSizePerBlock(), 1); cl = cl / bsz * bsz; }
        int64_t sb = std::max(si.stream->streamCacheResource().estimatePeakNeedBlocks(
                                  si.seq_len, cl, peak.decode_step, si.reserve_step, si.max_batch_size, pool_tag), 0);
        if (pool_tag.empty() && !si.safe_matched_keys.empty() && si.reusable_blocks_per_key > 0) {
            int64_t dk = 0;
            for (const auto k : si.safe_matched_keys) if (already_pinned_keys.count(k) || !counted.insert(k).second) ++dk;
            sb = std::max<int64_t>(0, sb - std::min<int64_t>(estimateInitialNeedBlocks(si.stream), dk * si.reusable_blocks_per_key));
        }
        peak.need_blocks += sb;
    }
    return peak;
}

}  // namespace

struct PDFusionRatioScheduler::AdmissionPeakState {
    std::vector<AdmissionStreamInfo> streams; AdmissionPeak peak;
    int64_t initial_need_blocks = 0, new_uncached_blocks_committed = 0, free_blocks = 0, reusable_full_blocks_per_key = 0;
    std::unordered_set<CacheKeyType> already_pinned_keys, round_claimed_keys;
};

PDFusionRatioScheduler::PDFusionRatioScheduler(const RuntimeConfig& runtime_config, const ModelConfig& model_config,
                                               const PDSepConfig& pd_sep_config, const ParallelismConfig& parallelism_config,
                                               const std::shared_ptr<KVCacheManager>& cache_manager,
                                               const kmonitor::MetricsReporterPtr metrics_reporter, const int max_score_len):
    FIFOSchedulerBase(runtime_config, model_config, pd_sep_config, parallelism_config, cache_manager, metrics_reporter),
    max_context_batch_size_(runtime_config.fifo_scheduler_config.max_context_batch_size),
    decode_prefill_step_(parseDecodePrefillRatio(runtime_config.fifo_scheduler_config.decode_prefill_ratio)),
    adaptive_prefill_chunk_size_(runtime_config.fifo_scheduler_config.adaptive_prefill_chunk_size),
    decode_since_prefill_(0), prefill_since_decode_(0),
    explicit_force_single_prefill_(runtime_config.fifo_scheduler_config.force_single_prefill) {
    RTP_LLM_LOG_INFO("max_generate_batch_size=[%zu], max_context_batch_size=[%ld], max_batch_tokens_size=[%zu]",
                     max_generate_batch_size_, max_context_batch_size_, max_batch_tokens_size_);
    RTP_LLM_LOG_INFO("pdfusion ratio scheduler role_type [%d], decode_prefill_ratio [%s], parsed step [%ld], "
                     "adaptive_prefill_chunk_size [%d], force_single_prefill [%d]",
                     static_cast<int>(pd_sep_config_.role_type), runtime_config.fifo_scheduler_config.decode_prefill_ratio.c_str(),
                     decode_prefill_step_, (int)adaptive_prefill_chunk_size_, (int)explicit_force_single_prefill_);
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
        // Evaluate waiting streams even when new_streams_ still holds active chunked prefills
        // (unless force_single_prefill is explicitly enabled) so newly arrived small/cached
        // requests (or completed async loads) can be admitted and batch-packed/promoted by
        // selectPrefillPrefix without starving behind all remaining chunks.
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
    if (prefill_chunk_size_ <= 0 || !adaptive_prefill_chunk_size_) return prefill_chunk_size_;
    const size_t b = running_streams_.size();
    int64_t cap = prefill_chunk_size_;
    if (b == 0) {
        cap = std::max<int64_t>(prefill_chunk_size_, 32768);
        if (max_batch_tokens_size_ > 0) cap = std::min<int64_t>(cap, max_batch_tokens_size_);
        if (max_generate_batch_size_ > 0 && max_seq_len_ > 0 && max_seq_len_ <= SIZE_MAX / max_generate_batch_size_)
            cap = std::min<int64_t>(cap, std::max<int64_t>(1, static_cast<int64_t>(max_generate_batch_size_ * max_seq_len_)));
    } else {
        cap = std::min<int64_t>(prefill_chunk_size_, b <= 3 ? 8192 : (b <= 7 ? 4096 : 2048));
    }
    // A multi-return candidate needs rows * block_size tokens for one aligned grant. Lift the
    // adaptive budget (bounded by the configured chunk size) for both idle and busy rounds.
    int64_t min_candidate_floor = 0;
    for (const auto& s : new_streams_) {
        const int64_t rows = s->currentBatchSize();
        const int64_t sbs  = s->seqSizePerBlock();
        if (rows > 0 && sbs > 0 && rows <= std::numeric_limits<int64_t>::max() / sbs) {
            min_candidate_floor = std::max(min_candidate_floor, rows * sbs);
        }
    }
    if (min_candidate_floor > 0) {
        cap = std::max(cap, std::min<int64_t>(prefill_chunk_size_, min_candidate_floor));
    }
    if (const int64_t bs = cache_manager_ ? cache_manager_->cacheConfig().seq_size_per_block : 0; bs > 0) {
        if (const int64_t al = (cap / bs) * bs; al > 0) cap = al;
        else if (prefill_chunk_size_ >= bs && (!max_batch_tokens_size_ || static_cast<int64_t>(max_batch_tokens_size_) >= bs)) cap = bs;
    }
    return std::max<int64_t>(cap, 1);
}

int64_t PDFusionRatioScheduler::effectiveDecodePrefillStep() const {
    return (adaptive_prefill_chunk_size_ && prefill_chunk_size_ > 0 && running_streams_.size() >= 8 && decode_prefill_step_ != 0)
               ? std::max<int64_t>(decode_prefill_step_, 4) : decode_prefill_step_;
}

PDFusionRatioScheduler::RoundType PDFusionRatioScheduler::chooseRound() {
    if (new_streams_.empty() && waiting_streams_.empty()) return RoundType::DECODE;
    if (running_streams_.empty() && pending_decode_streams_.empty()) return RoundType::PREFILL;
    const int64_t s = effectiveDecodePrefillStep();
    if (s == 0) return RoundType::PREFILL;
    return (s >= 1 ? decode_since_prefill_ >= s : prefill_since_decode_ < -s) ? RoundType::PREFILL : RoundType::DECODE;
}

void PDFusionRatioScheduler::buildAdmissionPeakState() {
    auto state = std::make_unique<AdmissionPeakState>();
    state->streams.reserve(loading_cache_streams_.size() + running_streams_.size() + pending_decode_streams_.size() + new_streams_.size() + waiting_streams_.size());
    int bs = 0;
    if (cache_manager_ && cache_manager_->initialized()) {
        const auto& cfg = cache_manager_->cacheConfig();
        const auto bt = cache_manager_->blockTreeCache();
        const auto cp = cache_manager_->cpSlotMapper();
        bs = cfg.seq_size_per_block;
        if (bt && bt->isDeviceCacheEnabled() && !bt->isDiskCacheEnabled() && !bt->isRemoteCacheEnabled()
            && (!cp || !cp->isSharded()) && pd_sep_config_.role_type != RoleType::DECODE && bs > 0) {
            int64_t fpk = 0;
            for (const auto& g : cfg.groups())
                if (g.policy.group_type == CacheGroupType::FULL && g.policy.enable_prefix_reuse && !g.policy.explicit_block_num && g.seqSizePerBlock() == bs) ++fpk;
            if (fpk > 0) {
                const auto snap = DeviceKeySnapshotHelper<std::decay_t<decltype(*bt)>>::get(*bt, cached_key_version_);
                if (snap.version != cached_key_version_) {
                    cached_keys_set_.clear(); cached_keys_set_.insert(snap.keys.begin(), snap.keys.end());
                    cached_key_version_ = snap.version;
                }
                if (!cached_keys_set_.empty()) {
                    state->reusable_full_blocks_per_key = fpk;
                    int64_t mf = cache_manager_->freeBlocksNum(), pm = INT64_MAX; bool hd = false;
                    for (const auto& ps : bt->poolMetrics()) if (ps.tier == Tier::DEVICE) { hd = true; pm = std::min<int64_t>(pm, ps.free_blocks); }
                    state->free_blocks = hd ? std::min(mf, pm) : mf;
                }
            }
        }
    }
    auto append = [&](const GenerateStreamPtr& s) {
        if (s->hasPendingAsyncBookkeeping()) s->waitPendingAsyncBookkeeping();
        int sl = s->seqLength(), mb = s->maxBatchSize();
        const auto tok = s->completeTokenIdsPtr();
        state->streams.push_back({s, remainingKVAllocationSteps(s), {}, 0, sl, tok ? std::min(tok->commonSeqLength(), sl) : sl,
                                  tok ? tok->getReserveStep() : static_cast<int>(s->reserveStep()), mb});
        state->initial_need_blocks += estimateInitialNeedBlocks(s);
        if (state->reusable_full_blocks_per_key > 0 && bs > 0 && s->hasCacheKeys()
            && s->streamCacheResource().reuseCache() && s->streamCacheResource().enableDeviceCache()) {
            size_t pinned = std::min<size_t>(static_cast<size_t>(std::max<int64_t>(0, s->localReuseLength()) / bs), s->cacheKeys(0).size());
            state->already_pinned_keys.insert(s->cacheKeys(0).begin(), s->cacheKeys(0).begin() + pinned);
        }
    };
    for (const auto* q : {&loading_cache_streams_, &running_streams_, &pending_decode_streams_, &new_streams_})
        for (const auto& s : *q) append(s);
    for (const auto& s : waiting_streams_) if (isAdmittedWaitingStream(s)) append(s);
    std::sort(state->streams.begin(), state->streams.end(), longerLifetimeFirst);
    state->peak = estimateApproximatePeak(state->streams, state->already_pinned_keys);
    admission_peak_state_ = std::move(state);
}

bool PDFusionRatioScheduler::tryAddToAdmissionPeakState(const GenerateStreamPtr& new_stream, int64_t initial_cap, int64_t lifecycle_cap) {
    auto& state = *admission_peak_state_;
    const bool enforce = !state.streams.empty();
    const int64_t raw_init = estimateInitialNeedBlocks(new_stream);
    std::vector<CacheKeyType> safe_keys; int64_t accounted_safe = 0;
    if (state.reusable_full_blocks_per_key > 0 && !cached_keys_set_.empty() && new_stream->curBlocksNum() == 0
        && new_stream->streamCacheResource().reuseCache() && new_stream->streamCacheResource().enableDeviceCache()) {
        const auto& cfg = cache_manager_->cacheConfig();
        if (const auto tok = new_stream->completeTokenIdsPtr(); tok && tok->batchSize() > 0) {
            const int bs = cfg.seq_size_per_block;
            const size_t max_k = static_cast<size_t>(cfg.maxPrefixReuseTokens(tok->seqLength())) / std::max(1, bs);
            std::vector<CacheKeyType> matched; matched.reserve(max_k);
            int64_t h = cfg.cache_key_hash_seed; const int* tids = tok->data(0);
            for (size_t i = 0; i < max_k; ++i) {
                int pos = static_cast<int>(i) * bs;
                h = hashInt64Array(h, tids + pos, tids + pos + bs);
                if (auto id = tok->imageCacheIdentity(pos, bs); !id.empty()) h = hashInt64Array(h, id.data(), id.data() + id.size());
                if (!cached_keys_set_.count(h)) break;
                matched.push_back(h);
            }
            while (!matched.empty() && (!tok->isValidReuseLength(matched.size() * bs, cfg.cache_min_replay_tokens)
                                        || !tok->isValidReuseLength(matched.size() * bs))) matched.pop_back();
            size_t np = 0;
            for (auto k : matched) if (!state.already_pinned_keys.count(k) && !state.round_claimed_keys.count(k)) ++np;
            size_t lost = std::min<size_t>(np, std::max<int64_t>(0, state.new_uncached_blocks_committed - state.free_blocks));
            safe_keys.assign(matched.begin(), matched.begin() + (matched.size() - lost));
            for (auto k : safe_keys) if (state.already_pinned_keys.count(k) || state.round_claimed_keys.count(k)) ++accounted_safe;
        }
    }
    const int64_t sr = std::min<int64_t>(raw_init, static_cast<int64_t>(safe_keys.size()) * state.reusable_full_blocks_per_key);
    const int64_t id = raw_init - std::min<int64_t>(sr, accounted_safe * state.reusable_full_blocks_per_key);
    if (enforce && (state.initial_need_blocks + id > initial_cap || state.peak.need_blocks > lifecycle_cap)) return false;
    int sl = new_stream->seqLength(), mb = new_stream->maxBatchSize();
    const auto st = new_stream->completeTokenIdsPtr();
    AdmissionStreamInfo cand{new_stream, remainingKVAllocationSteps(new_stream), std::move(safe_keys), state.reusable_full_blocks_per_key, sl,
                             st ? std::min(st->commonSeqLength(), sl) : sl, st ? st->getReserveStep() : static_cast<int>(new_stream->reserveStep()), mb};
    const auto cit = state.streams.insert(std::lower_bound(state.streams.begin(), state.streams.end(), cand, longerLifetimeFirst), std::move(cand));
    auto cp = estimateApproximatePeak(state.streams, state.already_pinned_keys);
    cp.need_blocks = std::max(cp.need_blocks, state.peak.need_blocks);
    if (enforce && cp.need_blocks > lifecycle_cap) { state.streams.erase(cit); return false; }
    state.initial_need_blocks += id; state.new_uncached_blocks_committed += (raw_init - sr);
    state.round_claimed_keys.insert(cit->safe_matched_keys.begin(), cit->safe_matched_keys.end());
    state.peak = cp;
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
        const auto   previous =
            estimateApproximatePeak(state.streams, state.already_pinned_keys, capacity.tag).need_blocks;
        if (enforce_capacity && (initial > (int64_t)initial_capacity || previous > (int64_t)capacity.available_blocks)) return false;
        previous_peaks.push_back(previous);
    }
    const int s_seq_len = new_stream->seqLength(), s_max_batch = new_stream->maxBatchSize();
    const auto s_tokens = new_stream->completeTokenIdsPtr();
    const int s_common = s_tokens ? std::min(s_tokens->commonSeqLength(), s_seq_len) : s_seq_len;
    const int s_reserve = s_tokens ? s_tokens->getReserveStep() : (int)new_stream->reserveStep();
    const AdmissionStreamInfo candidate{new_stream, remainingKVAllocationSteps(new_stream), {}, 0, s_seq_len, s_common, s_reserve, s_max_batch};
    const auto it = state.streams.insert(std::lower_bound(state.streams.begin(), state.streams.end(), candidate, longerLifetimeFirst), candidate);
    for (size_t id = 0; id < capacities.size(); ++id) {
        const auto peak = estimateApproximatePeak(state.streams, state.already_pinned_keys, capacities[id].tag).need_blocks;
        if (enforce_capacity && std::max(previous_peaks[id], peak) > (int64_t)capacities[id].available_blocks) { state.streams.erase(it); return false; }
    }
    return true;
}

bool PDFusionRatioScheduler::tryAdmitKVForPrefill(const GenerateStreamPtr& new_stream) {
    if (!cache_manager_) return false;
    if (!admission_peak_state_) buildAdmissionPeakState();
    const auto& weights = cache_manager_->cacheConfig().pool_block_weights;
    if (std::any_of(weights.begin(), weights.end(), [](const auto& item) { return item.second != 1; }))
        return tryAddToWeightedAdmissionPeakState(new_stream);
    const size_t available = cache_manager_->availableBlocksNum(), reserved = cache_manager_->reserveBlocksNum();
    return tryAddToAdmissionPeakState(new_stream, (int64_t)(available > reserved ? available - reserved : 0), (int64_t)available);
}

bool PDFusionRatioScheduler::classifyActivePrefillBatch() {
    const bool classified = !new_streams_.empty();
    for (auto it = new_streams_.begin(); it != new_streams_.end();) {
        const auto& stream = *it; stream->checkTimeoutAndHasError();
        const auto state = stream->getStatus();
        const bool terminal = stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone);
        if (state != StreamState::RUNNING || terminal) {
            if (state != StreamState::RUNNING && state != StreamState::FINISHED && !stream->hasError())
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "invalid active-prefill stream state");
            stream->moveToNext(); it = new_streams_.erase(it);
        } else if (!last_dispatched_prefill_streams_.count(stream.get()) || (stream->chunkedPrefillEnabled() && stream->isContextStream())) {
            ++it;
        } else {
            stream->setIsContextStream(false);
            auto current = it++; pending_decode_streams_.splice(pending_decode_streams_.end(), new_streams_, current);
        }
    }
    last_dispatched_prefill_streams_.clear(); has_unclassified_prefill_batch_ = false; return classified;
}

bool PDFusionRatioScheduler::promotePendingDecodeStreams() {
    bool processed = false;
    for (auto it = pending_decode_streams_.begin(); it != pending_decode_streams_.end();) {
        const auto& stream = *it; const auto state = stream->getStatus();
        if ((state != StreamState::RUNNING || stream->isContextStream()) && state != StreamState::FINISHED && !stream->hasError())
            stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "invalid pending-decode stream state");
        if (state == StreamState::RUNNING && !stream->hasError() && !stream->hasEvent(StreamEvents::GenerateDone)
            && !stream->streamCacheResource().reserveLinearReplaySlot()) { ++it; continue; }
        processed = true; const auto new_state = stream->moveToNext();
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
    return pending_decode_streams_.size() + new_streams_.size();
}
int64_t PDFusionRatioScheduler::decodeSincePrefillForTest() {
    std::lock_guard<mutex> lock(lock_); return decode_since_prefill_;
}
void PDFusionRatioScheduler::cancelExtraStreams() {
    cancelStreams(pending_decode_streams_); has_unclassified_prefill_batch_ = false;
    last_dispatched_prefill_streams_.clear(); cancelStreams(new_streams_);
}
int64_t PDFusionRatioScheduler::extraOnflightStreams() const { return pending_decode_streams_.size() + new_streams_.size(); }
size_t PDFusionRatioScheduler::extraInitedKVCacheStreams() const {
    auto cnt = [](const std::list<GenerateStreamPtr>& q) {
        size_t n = 0; for (const auto& s : q) if (s && s->curBlocksNum() > 0) ++n; return n;
    };
    return cnt(pending_decode_streams_) + cnt(new_streams_);
}
void PDFusionRatioScheduler::fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {
    collector.pending_decode_stream_size = pending_decode_streams_.size(); collector.decode_since_prefill = decode_since_prefill_;
}
void PDFusionRatioScheduler::appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const {
    appendTaskInfos(task_list, pending_decode_streams_); appendTaskInfos(task_list, new_streams_);
}

}  // namespace rtp_llm
