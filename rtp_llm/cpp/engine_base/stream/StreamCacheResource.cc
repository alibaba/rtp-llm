#include "rtp_llm/cpp/utils/RemoteCacheConfig.h"
#include "autil/EnvUtil.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"
#include <algorithm>
#include <limits>
#include <thread>

using namespace std;

namespace rtp_llm {

namespace {

std::shared_ptr<const CacheTopology> warmupCacheTopology() {
    static const auto topology = []() {
        constexpr auto kWarmupCacheTag  = "__warmup__";
        auto           spec             = std::make_shared<MHAKVCacheSpec>();
        spec->tag                       = kWarmupCacheTag;
        spec->seq_size_per_block        = 1;
        spec->kernel_seq_size_per_block = 1;

        GroupBase group;
        group.tag    = kWarmupCacheTag;
        group.spec   = std::move(spec);
        group.policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
        return CacheTopology::create({std::move(group)}, {{0, {kWarmupCacheTag}}});
    }();
    return topology;
}

}  // namespace

struct StreamCacheResource::PrefillResumeLoad final: AsyncContext, std::enable_shared_from_this<PrefillResumeLoad> {
    PrefillResumeLoad(std::shared_ptr<LoadAsyncContext>                                  canonical,
                      const std::vector<std::shared_ptr<const PrefillDeviceCheckpoint>>& candidates,
                      int                                                                reuse_block_tokens):
        canonical(std::move(canonical)),
        last_endpoint(candidates.front()->endpoint),
        reuse_block_tokens(reuse_block_tokens),
        restored(candidates.size()),
        pending(candidates.size()) {}

    void waitDone() override {
        if (canonical)
            canonical->waitDone();
        if (!skipExactWait())
            completion.waitDone();
    }
    void onDone(DoneCallback callback) override {
        if (!callback)
            return;
        auto notify = [weak     = weak_from_this(),
                       notified = std::make_shared<std::atomic<bool>>(false),
                       callback = std::move(callback)] {
            if (auto self = weak.lock(); self && self->done() && !notified->exchange(true))
                callback(self->errorInfo());
        };
        if (canonical)
            canonical->onDone([notify](ErrorInfo) { notify(); });
        completion.onDone([notify](const TransferResult&) { notify(); });
    }
    bool done() const override {
        return (!canonical || canonical->done()) && (skipExactWait() || completion.done());
    }
    bool success() const override {
        return done() && !canonicalStopped();
    }
    ErrorInfo errorInfo() const override {
        return canonicalStopped() ? canonical->errorInfo() : ErrorInfo::OkStatus();
    }
    void finish(size_t index, std::shared_ptr<const PrefillDeviceCheckpoint> source) {
        restored[index] = std::move(source);
        if (--pending == 0)
            completion.complete(TransferResult{});
    }

    // A terminal allocator abort can leave exact transfer buffers active. The
    // transport callback retains those buffers and this result until it drains.
    bool canonicalStopped() const {
        return canonical && canonical->done()
               && (canonical->deadlineExceeded() || canonical->mallocStatus() != MallocStatus::NONE);
    }

    bool skipExactWait() const {
        return canonicalStopped()
               || (canonical && canonical->success()
                   && canonical->matchedBlocks() * reuse_block_tokens > last_endpoint);
    }

    const std::shared_ptr<LoadAsyncContext>                     canonical;
    const size_t                                                last_endpoint;
    const size_t                                                reuse_block_tokens;
    std::vector<std::shared_ptr<const PrefillDeviceCheckpoint>> restored;
    std::atomic<size_t>                                         pending;
    TransferBatchAsyncContext                                   completion;
};

void StreamCacheResource::preparePrefillCheckpoints(size_t executed_end) {
    if (prepared_prefill_checkpoint_end_)
        return;
    if (!resume_copies_.empty())
        prepared_prefill_checkpoint_end_ = executed_end;
    if (!hasPrefillCheckpoints() || stream_->currentBatchSize() != 1) {
        return;
    }
    const size_t prefix = stream_->prefixLength();
    for (auto point : prefill_endpoint_candidates_->token_ends) {
        if (point <= prefix || point > executed_end) {
            continue;
        }
        auto checkpoint = resource_context_.cache_manager->preparePrefillCheckpoint(
            *prefill_endpoint_candidates_, *stream_->completeTokenIdsPtr(), *batch_kv_cache_resource_, prefix, point);
        if (checkpoint) {
            // Both copies run in the same batch. Seed a new checkpoint straight from the pinned
            // source when its history would otherwise depend on an unfinished continuation copy.
            for (auto& history : checkpoint->history_copies) {
                for (const auto& resume : resume_copies_) {
                    if (history.tag == resume.tag && history.src == resume.dst)
                        history.src = resume.src;
                }
            }
            round_checkpoints_.push_back(std::move(checkpoint));
            prepared_prefill_checkpoint_end_ = executed_end;
        }
    }
}

void StreamCacheResource::finishPrefillCheckpoints(size_t executed_end) {
    RTP_LLM_CHECK(prepared_prefill_checkpoint_end_ == executed_end);
    prepared_prefill_checkpoint_end_.reset();
    resume_copies_.clear();
    resume_source_.reset();
    for (auto& checkpoint : round_checkpoints_) {
        RTP_LLM_CHECK(checkpoint->endpoint <= executed_end);
        checkpoint->history_copies.clear();
    }
    completed_checkpoints_.insert(completed_checkpoints_.end(), round_checkpoints_.begin(), round_checkpoints_.end());
    round_checkpoints_.clear();
}

void StreamCacheResource::init(int batch_size) {
    prefill_resume_load_.reset();
    prepared_prefill_checkpoint_end_.reset();
    resume_source_.reset();
    resume_copies_.clear();
    prefill_endpoint_candidates_.reset();
    completed_checkpoints_.clear();
    round_checkpoints_.clear();
    batch_kv_cache_resource_->resetBatchSize(batch_size);
    // cache manager is null when warmup
    const auto topology = resource_context_.cache_manager ?
                              resource_context_.cache_manager->cacheConfig().topologyPtr() :
                              warmupCacheTopology();
    batch_kv_cache_resource_->initGroups(topology);
    resource_released_ = false;
}

void StreamCacheResource::releaseResource() {
    RTP_LLM_PROFILE_FUNCTION();
    if (!resource_context_.cache_manager) {
        return;
    }
    // Check against double release
    if (resource_released_) {
        RTP_LLM_LOG_ERROR("=== DOUBLE RELEASE CACHE RESOURCE DETECTED ===");
        RTP_LLM_LOG_ERROR("  stream_ ptr:                   %p", static_cast<void*>(stream_));
        RTP_LLM_LOG_ERROR("  stream alive (magic check):    %s",
                          stream_->isStreamAlive() ? "YES" : "NO (stream already destroyed!)");
        if (stream_->isStreamAlive()) {
            RTP_LLM_LOG_ERROR("  stream id:                     %s", stream_->streamLogTag().c_str());
            RTP_LLM_LOG_ERROR("  stream state:                  %s",
                              StreamStateToString(stream_->generate_status_->status).c_str());
            RTP_LLM_LOG_ERROR("  stream hasError:                %d", stream_->hasErrorWithoutLock());
            RTP_LLM_LOG_ERROR("  stream hasNumBeams:            %d", stream_->hasNumBeams());
        }
        RTP_LLM_LOG_ERROR("  batch_kv_cache_resource_ use_count: %ld", batch_kv_cache_resource_.use_count());
        RTP_LLM_LOG_ERROR("  curBlocksNum:                  %d", curBlocksNum());
        RTP_LLM_LOG_ERROR("  need_release_resource:         %d", need_release_resource_);
        RTP_LLM_LOG_ERROR("  fake_inited:                   %d", fake_inited_);
        RTP_LLM_LOG_ERROR("  batch_kv_cache_resource:       %s", batch_kv_cache_resource_->debugString().c_str());
        RTP_LLM_LOG_ERROR("  thread id:                     %lu",
                          std::hash<std::thread::id>{}(std::this_thread::get_id()));
        abort();
    }
    prefill_resume_load_.reset();
    if (allocator_load_context_ && !deferAllocatorLoadRelease()) {
        if (!resource_context_.cache_manager->abortPendingLoad(allocator_load_context_)) {
            RTP_LLM_LOG_DEBUG("allocator load was already committed or completed before release");
        }
        allocator_load_context_.reset();
    }
    // do not reuse cache from stopped beam search streams, whose states are likely corrupted
    if (!need_release_resource_ && (!stream_->hasNumBeams() || !stream_->hasErrorWithoutLock())) {
        return;
    }
    RTP_LLM_LOG_DEBUG("releaseResource: stream=%ld, curBlocksNum=%d, pd_kvcache_ref=%p",
                      stream_->streamId(),
                      curBlocksNum(),
                      pd_kvcache_ref_.get());
    tryReleaseKVBlock(curBlocksNum());
    batch_kv_cache_resource_->clearBlocks();
    resource_released_ = true;
}

void StreamCacheResource::publishCompletedDecode(size_t computed_end) {
    if (!pdLoadReady() || !remoteCacheDecodePublicationEnabled() || resource_context_.role_type != RoleType::DECODE
        || !resource_context_.cache_manager || !reuseCache() || stream_->hasErrorWithoutLock() || !computed_end
        || !stream_->hasEventWithoutLock(StreamEvents::GenerateDone)) return;
    auto& resource = *batch_kv_cache_resource_;
    if (resource.batchSize() != 1 || resource.dspark_decode_publication_unit
        || !resource.mayAttemptDecodePublication()) return;

    auto& manager = *resource_context_.cache_manager;
    const auto& config = manager.cacheConfig();
    try {
        // The storage plan owns its finalized keys. Local insertion still sees
        // the allocator's original keys and block rows, including its tail policy.
        const auto* append_only_source = stream_->maxBatchSize() == 1 && !stream_->hasNumBeams() ? &resource : nullptr;
        block_tree_cache_detail::ScopeRollback clear_keys([&resource] { resource.decode_publication_keys.reset(); });
        resource.decode_publication_keys = std::make_shared<const CacheKeysType>(buildDecodePublicationKeys(
            *stream_->completeTokenIdsPtr(), config.seq_size_per_block, computed_end,
            config.cache_key_hash_seed, append_only_source));
        (void)manager.captureCompletedDecode(resource, computed_end, true);
    } catch (const std::exception& error) {
        RTP_LLM_LOG_WARNING("optional D publication failed before submission: %s", error.what());
    } catch (...) {
        RTP_LLM_LOG_WARNING("optional D publication failed before submission");
    }
}

int StreamCacheResource::tryReleaseKVBlock(size_t nums) {
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_DEBUG("stream [%s] try release [%lu] blocks", stream_->streamLogTag().c_str(), nums);

    if (fake_inited_) {
        int max_blocks_num = curBlocksNum();
        int batch_size     = batch_kv_cache_resource_->batchSize();
        batch_kv_cache_resource_->clearBlocks();
        batch_kv_cache_resource_->resetBatchSize(batch_size);
        fake_inited_ = false;
        return max_blocks_num;
    }

    // NOTE: Currently only support releasing all blocks
    // Partial release (shrink) is not supported yet
    int total_blocks = curBlocksNum();
    RTP_LLM_CHECK(nums == total_blocks);

    if (total_blocks > 0) {
        FreeInfo free_info{batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), stream_->streamId()};
        if (pdLoadReady() && reuseCache() && !stream_->hasErrorWithoutLock()
            && stream_->getStatus() == StreamState::FINISHED) {
            const Tier target_tier = insertTarget();
            RTP_LLM_LOG_DEBUG("tryReleaseKVBlock: stream=%ld, inserting cache, curBlocksNum=%d, target_tier=%s",
                              stream_->streamId(),
                              total_blocks,
                              tierName(target_tier));
            const bool dspark_publication = batch_kv_cache_resource_->dspark_decode_publication_unit != 0;
            if (!dspark_publication && free_info.complete_token_ids->seqLength() > 0) {
                publishCompletedDecode(free_info.complete_token_ids->seqLength() - 1);
            }
            if (target_tier != Tier::NONE) {
                InsertInfo insert_info{
                    batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), false, target_tier, stream_->streamId()};
                if (prefill_endpoint_candidates_) {
                    insert_info.prefix_probe_token_count = prefill_endpoint_candidates_->prefix_probe_token_count;
                }
                for (const auto& checkpoint : completed_checkpoints_)
                    insert_info.prefix_probe_token_count =
                        std::max(insert_info.prefix_probe_token_count, checkpoint->endpoint);
                size_t resident_prefix_length = 0;
                resource_context_.cache_manager->insertIntoCache(insert_info, resident_prefix_length);
            }
            if (target_tier == Tier::DEVICE) {
                for (auto& checkpoint : completed_checkpoints_) {
                    const auto& manager = resource_context_.cache_manager;
                    manager->blockTreeCache()->publishPrefillCheckpoint(std::move(checkpoint),
                                                                        manager->cacheConfig().groupTags());
                }
            }
            if (dspark_publication && remoteCacheDecodePublicationEnabled()
                && resource_context_.role_type == RoleType::DECODE
                && stream_->hasEventWithoutLock(StreamEvents::GenerateDone)) {
                try {
                    if (resource_context_.cache_manager->tryDeferDSparkPublication(
                            free_info, stream_->maxBatchSize() == 1 && !stream_->hasNumBeams())) {
                        return total_blocks;
                    }
                } catch (const std::exception& error) {
                    RTP_LLM_LOG_WARNING("optional DSpark publication handoff failed: %s", error.what());
                } catch (...) {
                    RTP_LLM_LOG_WARNING("optional DSpark publication handoff failed");
                }
            }
        } else {
            RTP_LLM_LOG_DEBUG(
                "tryReleaseKVBlock: stream=%ld, NOT inserting cache, reuseCache=%d, hasError=%d, status=%s",
                stream_->streamId(),
                reuseCache(),
                stream_->hasErrorWithoutLock(),
                StreamStateToString(stream_->getStatus()).c_str());
        }

        completed_checkpoints_.clear();
        prepared_prefill_checkpoint_end_.reset();
        resume_source_.reset();
        resume_copies_.clear();
        round_checkpoints_.clear();
        resource_context_.cache_manager->free(free_info);
    }

    return total_blocks;
}

// TODO, 等待删除。
int StreamCacheResource::singleBatchNeedBlocks(int seq_len, int reserve_step) const {
    return resource_context_.cache_manager->singleBatchNeedBlocks(batch_kv_cache_resource_, seq_len, reserve_step);
}

int StreamCacheResource::estimatePeakNeedBlocks(
    int seq_len, int common_seq_len, int remaining_tokens, int reserve_step, int target_batch_size) const {
    return resource_context_.cache_manager->estimatePeakNeedBlocks(batch_kv_cache_resource_,
                                                                   seq_len,
                                                                   common_seq_len,
                                                                   remaining_tokens,
                                                                   reserve_step,
                                                                   reuseCache(),
                                                                   target_batch_size);
}

void StreamCacheResource::publishReuseLengths(int total, int host, int disk, int backend) {
    stream_->setReuseLength(total);
    stream_->setMtpTokenIndex(total);
    stream_->setInitialReuseLength(total);
    stream_->setLocalReuseLength(total - backend);
    stream_->setRemoteReuseLength(backend);
    stream_->setHostReuseLength(host);
    stream_->setDiskReuseLength(disk);
}

// TODO(xinfei.sxf) 保证这个函数的原子性
absl::Status StreamCacheResource::initKVBlock() {
    RTP_LLM_PROFILE_FUNCTION();
    // Decode side: first malloc should NOT use device cache, regardless of runtime config.
    // Follow-up allocations (incrKVBlock) use enableCacheLookup().
    if (fake_inited_) {
        return absl::InternalError("fake inited not allow to incr block");
    }

    MallocInfo malloc_info;
    malloc_info.batch_kv_cache_resource = batch_kv_cache_resource_;
    malloc_info.complete_token_ids      = stream_->completeTokenIdsPtr();
    malloc_info.request_id              = stream_->streamId();
    malloc_info.verbose                 = malloc_failed_times_ >= 10 ? malloc_failed_times_ % 100 == 0 : true;

    const bool disable_first_malloc_reuse =
        resource_context_.cache_manager->cacheConfig().disable_decode_first_malloc_device_reuse;
    const bool is_decode_role  = (resource_context_.role_type == RoleType::DECODE);
    const bool is_first_malloc = (batch_kv_cache_resource_->curBlocksNum() == 0);

    if (disable_first_malloc_reuse && is_decode_role && is_first_malloc) {
        malloc_info.reuse_cache         = false;
        malloc_info.enable_cache_lookup = false;
    } else {
        malloc_info.reuse_cache         = reuseCache();
        malloc_info.enable_cache_lookup = enableCacheLookup();
    }
    malloc_info.enable_remove_skipped_blocks = false;
    malloc_info.enable_storage_backend       = !skip_remote_cache_;

    auto&                                         manager = *resource_context_.cache_manager;
    std::weak_ptr<const PrefillDeviceCheckpoint>  resume_candidate;
    std::optional<PrefillEndpointCandidates>      candidates;
    std::weak_ptr<const PrefillDeviceCheckpoint>  device_alternative;
    CoordinatorCacheManager::PrefillMatchObserver on_prefill_match;
    const bool consider_precise_resume = is_first_malloc && resource_context_.role_type == RoleType::PREFILL
                                         && malloc_info.reuse_cache && enableDeviceCache() && stream_->isContextStream()
                                         && stream_->seqLength() == stream_->inputLength()
                                         && manager.supportsPrefillCheckpoints();
    if (consider_precise_resume) {
        on_prefill_match = [&](size_t canonical_prefix, bool pending_load) {
            // Ordinary request allocation can reclaim a prospective checkpoint under pressure.
            if (!pending_load) {
                resume_candidate = manager.matchPrefillResume(malloc_info, canonical_prefix);
                if (enableMemoryCache())
                    device_alternative = manager.matchPrefillResume(
                        malloc_info, canonical_prefix, /*allow_pending_parent=*/false, /*device_only=*/true);
            }
            if (!prefill_endpoint_candidates_)
                candidates = manager.identifyPrefillEndpoints(malloc_info);
        };
    }
    MallocResult result = manager.malloc(malloc_info, on_prefill_match);
    recordCacheReuseMallocResult(result);
    if (!result.success) {
        malloc_failed_times_++;
        switch (result.status) {
            case MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED:
                return absl::UnavailableError("kv cache is temporarily unavailable");
            case MallocStatus::PERMANENT_RESOURCE_EXHAUSTED:
                return absl::ResourceExhaustedError("request exceeds usable kv cache capacity");
            case MallocStatus::INTERNAL_ERROR:
                return absl::InternalError("malloc failed");
            case MallocStatus::NONE:
                RTP_LLM_LOG_ERROR("malloc returned failure without an error status, request_id=%ld",
                                  malloc_info.request_id);
                return absl::InternalError("malloc failed without an error status");
        }
        RTP_LLM_LOG_ERROR("malloc returned failure with unknown status=%d, request_id=%ld",
                          static_cast<int>(result.status),
                          malloc_info.request_id);
        return absl::InternalError("malloc failed with unknown status");
    }

    if (candidates)
        prefill_endpoint_candidates_ = std::move(candidates);

    // Ordinary HOST/DISK and backend reuse become visible only after settlement.
    publishReuseLengths(result.reuse_len, 0, 0, 0);
    allocator_load_context_ = std::move(result.async_context);
    if (consider_precise_resume && !allocator_load_context_ && !enableMemoryCache()) {
        resume_source_ = manager.bindPrefillResume(*batch_kv_cache_resource_, resume_candidate, resume_copies_);
        if (resume_source_)
            publishReuseLengths(resume_source_->endpoint, 0, 0, 0);
    } else if (consider_precise_resume) {
        std::vector<std::shared_ptr<const PrefillDeviceCheckpoint>> exact;
        auto       canonical  = std::dynamic_pointer_cast<LoadAsyncContext>(allocator_load_context_);
        const auto projection = manager.cacheProjection();
        if (canonical) {
            // The canonical load can retain its Device+Host or Device-only
            // prefix after a lower tier fails. Probe each possible parent.
            std::optional<size_t> previous;
            for (size_t blocks : {canonical->localMatchedBlocks(),
                                  canonical->deviceHostMatchedBlocks(),
                                  static_cast<size_t>(result.reuse_len / projection.reuseBlockTokens())}) {
                if (previous == blocks)
                    continue;
                previous = blocks;
                const size_t parent = projection.reuseTokens(blocks);
                auto         best   = manager.matchPrefillResume(malloc_info, parent, /*allow_pending_parent=*/true);
                auto         device = enableMemoryCache() ?
                                          manager.matchPrefillResume(
                                      malloc_info, parent, /*allow_pending_parent=*/true, /*device_only=*/true) :
                                          nullptr;
                if (best)
                    exact.push_back(best);
                if (device && device != best)
                    exact.push_back(std::move(device));
            }
        } else {
            auto best   = manager.blockTreeCache()->pinPrefillCheckpoint(resume_candidate);
            auto device = manager.blockTreeCache()->pinPrefillCheckpoint(device_alternative);
            if (best)
                exact.push_back(best);
            if (device && device != best)
                exact.push_back(std::move(device));
        }
        if (!exact.empty()) {
            prefill_resume_load_ = std::make_shared<PrefillResumeLoad>(canonical, exact, projection.reuseBlockTokens());
            for (size_t i = 0; i < exact.size(); ++i) {
                manager.blockTreeCache()->restorePrefillCheckpoint(
                    std::move(exact[i]),
                    [load = prefill_resume_load_, i](auto restored) { load->finish(i, std::move(restored)); });
            }
            if (!allocator_load_context_ && prefill_resume_load_->done())
                applyRestoredPrefillResume();
        }
    }
    return absl::OkStatus();
}

void StreamCacheResource::applyRestoredPrefillResume() {
    auto load = std::move(prefill_resume_load_);
    if (!load || load->skipExactWait())
        return;
    const auto&  manager    = *resource_context_.cache_manager;
    const auto&  projection = manager.cacheProjection();
    const size_t local      = stream_->localReuseLength();
    const size_t ready      = stream_->reuseLength();
    for (auto& source : load->restored) {
        if (!source)
            continue;
        const size_t parent = source->canonical_path.size() * projection.canonicalTokenStride();
        if (parent > local || source->endpoint <= local || source->endpoint < ready)
            continue;
        resume_source_ =
            manager.bindRestoredPrefillResume(*batch_kv_cache_resource_, std::move(source), resume_copies_);
        if (resume_source_)
            break;
    }
    if (!resume_source_)
        return;
    // An exact extension may have several media for the same tokens.
    // Attribute its length once, to the slowest required source.
    bool       from_host   = false;
    bool       from_disk   = false;
    const auto record_tier = [&](const auto& page) {
        from_host |= page.source_tier == Tier::HOST;
        from_disk |= page.source_tier == Tier::DISK;
    };
    for (const auto& page : resume_source_->pages)
        record_tier(page);
    for (const auto& [slot, page] : resume_source_->history_pages)
        record_tier(page);
    const int end   = resume_source_->endpoint;
    const int extra = end - local;
    batch_kv_cache_resource_->cacheResource(0).setStorageBackendReuseBlockNum(0);
    publishReuseLengths(end,
                        stream_->hostReuseLength() + (from_host && !from_disk ? extra : 0),
                        stream_->diskReuseLength() + (from_disk ? extra : 0),
                        0);
}

void StreamCacheResource::clearCacheReuseState() {
    stream_->setReuseLength(0);
    stream_->setMtpTokenIndex(0);
    stream_->setInitialReuseLength(0);
    stream_->setHostReuseLength(0);
    stream_->setDiskReuseLength(0);
    stream_->setLocalReuseLength(0);
    stream_->setRemoteReuseLength(0);
}

void StreamCacheResource::recordCacheReuseMallocResult(const MallocResult& result) {
    cache_timing_.local_cache_match_us += std::max<int64_t>(result.match_cost_time_us, 0);
    cache_reuse_metrics_.device_input_length    = result.device_input_length;
    cache_reuse_metrics_.match_cost_time_us     = result.match_cost_time_us;
    cache_reuse_metrics_.report_match_cost_time = result.match_end_time_us > 0;
    malloc_begin_time_us_                       = result.malloc_begin_time_us;
    cache_reuse_metrics_.load_attempted         = result.load_attempted;

    // A retry must not inherit the previous attempt's metrics, even when it no longer needs a load.
    cache_reuse_metrics_.load_success                  = false;
    cache_reuse_metrics_.report_load_metrics           = false;
    cache_reuse_metrics_.report_load_wait_latency      = false;
    cache_reuse_metrics_.load_wait_latency_us          = 0;
    cache_reuse_metrics_.report_match_to_ready_latency = false;
    cache_reuse_metrics_.match_to_ready_latency_us     = 0;
    cache_reuse_metrics_.load_prepare_latency_us       = result.load_prepare_latency_us;
    if (!result.load_attempted) {
        if (result.match_end_time_us > 0) {
            cache_reuse_metrics_.match_to_ready_latency_us =
                std::max<int64_t>(currentTimeUs() - malloc_begin_time_us_, 0);
            cache_reuse_metrics_.report_match_to_ready_latency = true;
        }
        return;
    }

    load_wait_begin_time_us_ = currentTimeUs();
    if (!result.success) {
        clearCacheReuseState();
        cache_reuse_metrics_.load_success              = false;
        cache_reuse_metrics_.report_load_metrics       = true;
        cache_reuse_metrics_.match_to_ready_latency_us = std::max<int64_t>(currentTimeUs() - malloc_begin_time_us_, 0);
        cache_reuse_metrics_.report_match_to_ready_latency = true;
    }
}

void StreamCacheResource::publishAllocatorReuse(const LoadAsyncContext& context, bool local_only) {
    const size_t local = local_only ? context.deviceReadyBlocks() : context.localMatchedBlocks();
    const size_t total = local_only ? local : context.matchedBlocks();
    const size_t host  = context.matchedBlocks(Tier::HOST, local);
    const size_t disk  = context.matchedBlocks(Tier::DISK, local);
    RTP_LLM_CHECK_WITH_INFO(total >= local && host <= local && disk <= local - host,
                            "invalid allocator reuse counts: total=%zu local=%zu host=%zu disk=%zu",
                            total,
                            local,
                            host,
                            disk);
    const auto& cache      = *resource_context_.cache_manager;
    const auto  projection = cache.cacheProjection();
    const int   tokens     = projection.reuseBlockTokens();
    RTP_LLM_CHECK_WITH_INFO(tokens > 0 && total <= static_cast<size_t>(std::numeric_limits<int>::max()) / tokens,
                            "allocator reuse token count exceeds int range: blocks=%zu tokens=%d",
                            total,
                            tokens);
    const size_t backend = total - local;
    // Initial allocation shares the matched prefix across all batches.
    for (int batch = 0; batch < batch_kv_cache_resource_->batchSize(); ++batch) {
        auto& resource = batch_kv_cache_resource_->cacheResource(batch);
        resource.setDeviceReuseBlockNum(local - host - disk);
        resource.setMemoryReuseBlockNum(host);
        resource.setDiskReuseBlockNum(disk);
        resource.setStorageBackendReuseBlockNum(backend);
    }
    publishReuseLengths(CpManager::reuseTokens(total, tokens),
                        CpManager::reuseTokens(host, tokens),
                        CpManager::reuseTokens(disk, tokens),
                        CpManager::reuseTokens(backend, tokens));
}

absl::Status StreamCacheResource::finalizeAllocatorLoad() {
    const bool load_success  = allocator_load_context_->success();
    const auto error         = allocator_load_context_->errorInfo();
    const auto load_context  = std::dynamic_pointer_cast<LoadAsyncContext>(allocator_load_context_);
    auto       malloc_status = load_context == nullptr ? MallocStatus::NONE : load_context->mallocStatus();
    const bool timed_out     = load_context && load_context->deadlineExceeded();
    if (timed_out) {
        deferAllocatorLoadRelease();
    }
    if (load_success) {
        RTP_LLM_CHECK(load_context != nullptr);
        publishAllocatorReuse(*load_context, false);
    } else if (!timed_out && resource_context_.role_type == RoleType::PREFILL && malloc_status == MallocStatus::NONE) {
        const bool backend_timeout = load_context && load_context->backendTimedOut();
        skip_remote_cache_         = skip_remote_cache_ || backend_timeout;
        const auto& manager = resource_context_.cache_manager;
        const int   ready_length =
            load_context ? manager->cacheProjection().reuseTokens(load_context->deviceReadyBlocks()) : 0;
        const bool reuse_local =
            load_context && (load_context->localLoadSucceeded() || ready_length > stream_->reuseLength());
        const int reuse_length = reuse_local ? ready_length : stream_->reuseLength();
        if (!resource_context_.cache_manager->detachSharedBlocksForRecompute(batch_kv_cache_resource_, reuse_length)) {
            // Re-enter admission with no request refs if detaching the writable
            // suffix cannot fit. Never compute into cache/other-request blocks.
            resource_context_.cache_manager->free({batch_kv_cache_resource_, stream_->completeTokenIdsPtr()});
            clearCacheReuseState();
            malloc_status = MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED;
        } else if (reuse_local) {
            publishAllocatorReuse(*load_context, true);
        } else {
            stream_->setHostReuseLength(0);
            stream_->setDiskReuseLength(0);
        }
    } else {
        clearCacheReuseState();
    }
    if (!cache_reuse_metrics_.report_load_metrics) {
        const int64_t load_end_time_us                = currentTimeUs();
        cache_reuse_metrics_.load_success             = load_success;
        cache_reuse_metrics_.report_load_metrics      = true;
        cache_reuse_metrics_.report_load_wait_latency = true;
        cache_reuse_metrics_.load_wait_latency_us = std::max<int64_t>(load_end_time_us - load_wait_begin_time_us_, 0);
        cache_reuse_metrics_.match_to_ready_latency_us = std::max<int64_t>(load_end_time_us - malloc_begin_time_us_, 0);
        cache_reuse_metrics_.report_match_to_ready_latency = true;
        if (load_context) {
            const auto timing = load_context->loadTiming();
            cache_timing_.memory_cache_load_us += timing.memory_load_us;
            cache_timing_.disk_cache_load_us += timing.disk_load_us;
            cache_timing_.remote_cache_match_us += timing.backend_match_us;
            cache_timing_.remote_cache_read_us += timing.backend_read_us;
            cache_timing_.cache_join_wait_us += timing.join_wait_us;
            cache_timing_.memory_cache_load_blocks += timing.memory_load_blocks;
            cache_timing_.remote_cache_load_blocks += timing.remote_load_blocks;
        }
        cache_timing_.cache_load_wait_us += cache_reuse_metrics_.load_wait_latency_us;
    }
    allocator_load_context_.reset();

    if (timed_out) {
        return absl::DeadlineExceededError("match-to-ready deadline exceeded");
    }
    if (load_success) {
        return absl::OkStatus();
    }
    if (malloc_status == MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED) {
        return absl::UnavailableError("allocator load materialization is temporarily out of KV blocks");
    }
    if (malloc_status == MallocStatus::PERMANENT_RESOURCE_EXHAUSTED) {
        return absl::ResourceExhaustedError("allocator load materialization exceeds KV cache capacity");
    }
    if (malloc_status == MallocStatus::INTERNAL_ERROR) {
        return absl::InternalError("allocator load materialization failed");
    }
    if (resource_context_.role_type == RoleType::PREFILL) {
        return absl::OkStatus();
    }
    const std::string error_text = error.ToString();
    if (error.code() == ErrorCode::DEADLINE_EXCEEDED) {
        return absl::DeadlineExceededError(error_text.empty() ? "allocator load timed out" : error_text);
    }
    return absl::InternalError(error_text.empty() ? "allocator load failed" : "allocator load failed: " + error_text);
}

bool StreamCacheResource::deferAllocatorLoadRelease() {
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(allocator_load_context_);
    if (!context || !context->needBackendMatch()) {
        return false;
    }
    auto replacement = std::make_shared<BatchKVCacheResource>();
    replacement->resetBatchSize(batch_kv_cache_resource_->batchSize());
    replacement->initGroups(resource_context_.cache_manager->cacheConfig().topologyPtr());
    context->deferRelease(batch_kv_cache_resource_);
    batch_kv_cache_resource_ = std::move(replacement);
    allocator_load_context_.reset();
    return true;
}

void StreamCacheResource::reportCacheReuseMetrics() {
    if (stream_->metrics_reporter_ == nullptr || !reuseCache()) {
        return;
    }
    cache_reuse_metrics_.kv_cache_reuse_length            = stream_->initialReuseLength();
    cache_reuse_metrics_.stream_cache_device_reuse_length = stream_->deviceReuseLength();
    cache_reuse_metrics_.stream_cache_memory_reuse_length = stream_->hostReuseLength();
    cache_reuse_metrics_.stream_cache_disk_reuse_length   = stream_->diskReuseLength();
    cache_reuse_metrics_.stream_cache_remote_reuse_length = stream_->remoteReuseLength();
    cache_reuse_metrics_.report_reuse_metrics             = true;
    kmonitor::MetricsTags tags;
    stream_->metrics_reporter_->report<RtpLLMCacheReuseMetrics, RtpLLMCacheReuseMetricsCollector>(
        &tags, &cache_reuse_metrics_);
}

std::shared_ptr<AsyncContext> StreamCacheResource::allocatorLoadWaitContext() const {
    return prefill_resume_load_ ? prefill_resume_load_ : allocator_load_context_;
}

absl::Status StreamCacheResource::finalizeCacheLoads() {
    auto status = allocator_load_context_ ? finalizeAllocatorLoad() : absl::OkStatus();
    if (status.ok())
        applyRestoredPrefillResume();
    else
        prefill_resume_load_.reset();
    return status;
}

std::optional<absl::Status> StreamCacheResource::pollAllocatorLoad() {
    auto context = allocatorLoadWaitContext();
    if (!context)
        return absl::OkStatus();
    if (!context->done())
        return std::nullopt;
    return finalizeCacheLoads();
}

absl::Status StreamCacheResource::waitForAllocatorLoad() {
    auto context = allocatorLoadWaitContext();
    if (!context)
        return absl::OkStatus();
    context->waitDone();
    if (!context->done())
        return absl::InternalError("allocator load context is non-terminal after waitDone");
    return finalizeCacheLoads();
}

absl::Status StreamCacheResource::incrKVBlock(int seq_len_override) {
    RTP_LLM_PROFILE_FUNCTION();
    // TODO(xinfei.sxf) add reserver_blocks
    if (fake_inited_) {
        return absl::InternalError("fake inited not allow to incr block");
    }

    MallocInfo malloc_info;
    malloc_info.batch_kv_cache_resource      = batch_kv_cache_resource_;
    malloc_info.complete_token_ids           = stream_->completeTokenIdsPtr();
    malloc_info.request_id                   = stream_->streamId();
    malloc_info.verbose                      = malloc_failed_times_ >= 10 ? malloc_failed_times_ % 100 == 0 : true;
    malloc_info.reuse_cache                  = reuseCache();
    malloc_info.enable_cache_lookup          = enableCacheLookup();
    malloc_info.enable_remove_skipped_blocks = true;
    malloc_info.incr_seq_len_override        = seq_len_override;

    auto result = resource_context_.cache_manager->malloc(malloc_info);
    if (!result.success) {
        malloc_failed_times_++;
        return absl::InternalError("malloc failed");
    }

    if (result.reuse_len > 0) {
        publishReuseLengths(result.reuse_len, 0, 0, 0);
    }
    if (result.async_context) {
        const bool aborted = resource_context_.cache_manager->abortPendingLoad(result.async_context);
        if (!aborted) {
            RTP_LLM_LOG_DEBUG("incremental allocator load was already committed before rejection");
        }
        return absl::FailedPreconditionError("async incremental KV block allocation is unsupported");
    }

    return absl::OkStatus();
}

bool StreamCacheResource::asyncLoadCache() {
    RTP_LLM_PROFILE_FUNCTION();
    return allocatorLoadWaitContext() != nullptr;
}

std::shared_ptr<AsyncContext> StreamCacheResource::takeLoadCompletionContext() {
    auto context = allocatorLoadWaitContext();
    if (!context || notified_load_context_.lock() == context)
        return nullptr;
    notified_load_context_ = context;
    return context;
}

bool StreamCacheResource::loadCacheDone() {
    if (auto context = allocatorLoadWaitContext()) {
        if (!context->done())
            return false;
        const bool      success = !allocator_load_context_ || allocator_load_context_->success();
        const ErrorInfo error = allocator_load_context_ ? allocator_load_context_->errorInfo() : ErrorInfo::OkStatus();
        const auto      load_context = std::dynamic_pointer_cast<LoadAsyncContext>(allocator_load_context_);
        const int64_t   completed_us = prefill_resume_load_ ? currentTimeUs() :
                                       load_context         ? load_context->completionTimeUs() :
                                                              0;
        if (completed_us > 0)
            stream_->endCacheExposedWaitWithoutLock(completed_us);
        const auto status = finalizeCacheLoads();
        if (status.ok()) {
            // Successful pages were ready when the transfer settled, even if the
            // scheduler only observes them after another batch finishes.
            stream_->recordKvReadyTime(success && completed_us > 0 ? completed_us : currentTimeUs());
        }
        if (!success && !absl::IsUnavailable(status)) {
            RTP_LLM_LOG_WARNING(
                "block tree load failed, stream=%ld error=%s", stream_->streamId(), error.ToString().c_str());
        }
        if (absl::IsUnavailable(status)) {
            ++malloc_failed_times_;
            stream_->generate_status_->clearLoadInitiated();
            reportMallocRetry();
        } else if (!status.ok()) {
            stream_->reportEventWithoutLock(StreamEvents::Error,
                                            absl::IsDeadlineExceeded(status) ? ErrorCode::LOAD_CACHE_TIMEOUT :
                                                                               ErrorCode::MALLOC_FAILED,
                                            std::string(status.message()));
        }
    }
    return true;
}

// TODO, delete it soon
int StreamCacheResource::curBlocksNum() const {
    return batch_kv_cache_resource_->curBlocksNum();
}

bool StreamCacheResource::isContextStream() const {
    RTP_LLM_CHECK_WITH_INFO(stream_ != nullptr, "StreamCacheResource::isContextStream called with null stream");
    return stream_->isContextStream();
}

const BatchKVCacheResource& StreamCacheResource::kvCache() const {
    batch_kv_cache_resource_->check();
    return *batch_kv_cache_resource_;
}

BatchKVCacheResource& StreamCacheResource::kvCacheMutable() {
    batch_kv_cache_resource_->check();
    return *batch_kv_cache_resource_;
}

void StreamCacheResource::setKVCache(const BatchKVCacheResource& kv_cache_resource) {
    *batch_kv_cache_resource_ = kv_cache_resource;
}

bool StreamCacheResource::updateKVBlock(const std::vector<int>& block_src_batch, bool copy_last_block) {
    return resource_context_.cache_manager->updateKVBlock(
        batch_kv_cache_resource_, block_src_batch, copy_last_block, block_update_mapping_);
}

bool StreamCacheResource::hasCacheKeys() const {
    return batch_kv_cache_resource_->hasCacheKeys();
}

const CacheKeysType& StreamCacheResource::cacheKeys(int32_t batch_id) const {
    return batch_kv_cache_resource_->cacheKeys(batch_id);
}

void StreamCacheResource::fakeInitKVBlock(size_t reserved_blocks) {
    fake_inited_ = true;
    batch_kv_cache_resource_->resetBatchSize(stream_->maxBatchSize());
    const auto topology = resource_context_.cache_manager ?
                              resource_context_.cache_manager->cacheConfig().topologyPtr() :
                              warmupCacheTopology();
    batch_kv_cache_resource_->initGroups(topology);

    reserved_blocks = std::max(1ul, reserved_blocks);
    batch_kv_cache_resource_->resizeBlocks(reserved_blocks, 0);
}

int StreamCacheResource::mallocFailedTimes() const {
    return malloc_failed_times_;
}

void StreamCacheResource::reportMallocRetry() const {
    if (!stream_->metrics_reporter_) {
        return;
    }
    RtpLLMCacheOperationMetricsCollector collector;
    collector.operation_type = RtpLLMCacheOperationMetricsCollector::OpType::MALLOC_RETRY;
    stream_->metrics_reporter_->report<RtpLLMCacheOperationMetrics, RtpLLMCacheOperationMetricsCollector>(nullptr,
                                                                                                          &collector);
}

bool StreamCacheResource::reuseCache() const {
    // AND logic: global REUSE_CACHE=1 AND per-request reuse_cache both must be true.
    // Per-request field flows frontend → FlexLB → engine via protobuf.
    return !stream_->generateConfig()->isPrefillOnly() && resource_context_.reuse_cache
           && (resource_context_.ignore_request_cache_switches || stream_->reuseCache());
}

bool StreamCacheResource::enableMemoryCache() const {
    // Local tiers are deployment policy; request fields remain wire-compatible only.
    return resource_context_.enable_memory_cache;
}

bool StreamCacheResource::enableDeviceCache() const {
    return resource_context_.enable_device_cache;
}

bool StreamCacheResource::enableDiskCache() const {
    return resource_context_.enable_disk_cache;
}

bool StreamCacheResource::enableCacheLookup() const {
    const bool any_global_tier = resource_context_.enable_device_cache || resource_context_.enable_memory_cache
                                 || resource_context_.enable_disk_cache || resource_context_.enable_remote_cache;
    return reuseCache() && any_global_tier;
}

Tier StreamCacheResource::insertTarget() const {
    if (!reuseCache()) {
        return Tier::NONE;
    }
    if (enableDeviceCache()) {
        return Tier::DEVICE;
    }
    return Tier::NONE;
}

void StreamCacheResource::swapLinearBlocks(int32_t batch_id, size_t rhs, size_t lhs) {
    if (rhs == lhs) {
        return;
    }

    for (const auto& group : resource_context_.cache_manager->cacheConfig().topology().groups()) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            batch_kv_cache_resource_->swapBlocks(batch_id, group.tag, rhs, lhs);
        }
    }
}

void StreamCacheResource::holdKVCacheForPDSep() {
    auto&       resource   = batch_kv_cache_resource_->cacheResource(0);
    const auto& cache_keys = resource.cacheKeys();
    auto        ref = resource_context_.cache_manager->incrKVCacheRef(resource, cache_keys, /*is_connector=*/true);
    if (ref) {
        pd_kvcache_ref_ = std::move(ref);
    }
}

void StreamCacheResource::releaseKVCacheForPDSep() {
    pd_kvcache_ref_.reset();
}
}  // namespace rtp_llm
