#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerDecodeRead.h"

#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBufferUtil.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/PipelineLayoutCodec.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/RouteCodec.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/ShardLayoutFactory.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "autil/LockFreeThreadPool.h"
#include <algorithm>
#include <memory>
#include <limits>
#include <optional>
#include <set>

namespace rtp_llm {
namespace {
// Keep kickoff bounded: connection acquisition/reconnection may block, while
// completion events and deadlines remain isolated on the read context checker.
constexpr size_t kAsyncReadThreadCount = 4;
constexpr size_t kAsyncReadQueueSize   = 1024;
constexpr size_t kMaxPlanCacheEntries  = 64;

P2PConnectorSchedulerConfig normalizedSchedulerConfig(P2PConnectorSchedulerConfig config) {
    // Preserve the existing non-positive-value fallback, using the shared
    // current default. Bound the positive budget to the wire timeout range.
    const auto configured_timeout = config.load_cache_timeout_ms;
    config.load_cache_timeout_ms  = configured_timeout > 0 ?
                                        std::min<int64_t>(configured_timeout, std::numeric_limits<int32_t>::max()) :
                                        PDSepConfig{}.load_cache_timeout_ms;
    if (config.load_cache_timeout_ms != configured_timeout) {
        RTP_LLM_LOG_WARNING("P2P load timeout normalized: configured=%ld effective=%ld",
                            configured_timeout,
                            config.load_cache_timeout_ms);
    }
    return config;
}
}  // namespace

P2PSchedulerDecodeRead::P2PSchedulerDecodeRead(P2PConnectorSchedulerConfig                config,
                                               const kmonitor::MetricsReporterPtr&        metrics_reporter,
                                               const std::shared_ptr<P2PBroadcastClient>& tp_broadcast_client):
    config_(normalizedSchedulerConfig(std::move(config))),
    metrics_reporter_(metrics_reporter),
    tp_broadcast_client_(tp_broadcast_client) {}

P2PSchedulerDecodeRead::~P2PSchedulerDecodeRead() {
    if (checker_) {
        checker_->stop();
    }
    if (control_pool_) {
        control_pool_->stop(autil::ThreadPool::STOP_AFTER_QUEUE_EMPTY);
        control_pool_->join();
        control_pool_.reset();
    }
    if (async_read_pool_) {
        async_read_pool_->stop(autil::ThreadPool::STOP_AFTER_QUEUE_EMPTY);
        async_read_pool_->join();
        async_read_pool_.reset();
    }
}

bool P2PSchedulerDecodeRead::init(const std::string& process_id) {
    server_caller_ = std::make_shared<DecodeLoadHelper>(config_.worker_addrs, config_.parallelism_config.tp_size);

    auto async_read_pool = std::make_shared<autil::LockFreeThreadPool>(
        kAsyncReadThreadCount, kAsyncReadQueueSize, nullptr, "P2PAsyncReadKickoff");
    if (!async_read_pool->start()) {
        RTP_LLM_LOG_ERROR("P2PSchedulerDecodeRead init failed: async read pool start failed");
        return false;
    }
    async_read_pool_ = std::move(async_read_pool);

    // A read has at most one control job in flight. Control RPCs can progress
    // while kickoff threads are stalled in channel creation or D2H.
    control_pool_ = std::make_shared<autil::LockFreeThreadPool>(4, 16, nullptr, "P2PReadControl");
    if (!control_pool_->start()) {
        RTP_LLM_LOG_ERROR("P2PSchedulerDecodeRead init failed: control pool start failed");
        control_pool_.reset();
        async_read_pool_->stop();
        async_read_pool_.reset();
        return false;
    }
    checker_ = std::make_shared<P2PConnectorAsyncReadContextChecker>();
    if (!checker_->init(metrics_reporter_, tp_broadcast_client_, control_pool_, config_)) {
        RTP_LLM_LOG_ERROR("P2PSchedulerDecodeRead init failed: checker init failed");
        control_pool_->stop();
        control_pool_.reset();
        async_read_pool_->stop();
        async_read_pool_.reset();
        return false;
    }

    return true;
}

std::shared_ptr<const PlanResult> P2PSchedulerDecodeRead::planFor(int                prefill_tp_size,
                                                                  int                prefill_cp_size,
                                                                  const std::string& unique_key,
                                                                  const std::string& prefill_pipeline_layout) {
    const auto offset = KVCacheTransferPlanner::sourceReplicaOffset(unique_key, prefill_tp_size);
    const auto key    = std::make_tuple(prefill_tp_size, prefill_cp_size, offset, prefill_pipeline_layout);
    {
        std::lock_guard<std::mutex> lock(plan_cache_mutex_);
        auto                        it = plan_cache_.find(key);
        if (it != plan_cache_.end()) {
            return it->second;
        }
    }

    std::shared_ptr<const PlanResult> result;
    if (config_.parallelism_config.pp_size > 1 || !prefill_pipeline_layout.empty()) {
        result = std::make_shared<const PlanResult>(
            planP2PPipelineTransfer(prefill_pipeline_layout, config_.pipeline_layout, unique_key));
    } else {
        const auto& tags = config_.topology->groupTags();
        if (std::find(tags.begin(), tags.end(), kM3ProDSparkWindowCacheTag) != tags.end()) {
            return std::make_shared<const PlanResult>(PlanResult{
                {}, ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                              "DSpARK draft window requires a versioned Prefill peer layout")});
        }
        auto dst_layout = ShardLayoutFactory::fromTopology(
            *config_.topology, config_.parallelism_config, RoleType::DECODE, config_.cache_key_tokens_per_block);
        dst_layout.use_group_cache_transfer_policy = config_.use_group_cache_transfer_policy;
        dst_layout.use_mla                         = config_.use_mla;
        const auto src_layout =
            ShardLayoutFactory::peerOf(dst_layout, prefill_tp_size, prefill_cp_size > 1, RoleType::PREFILL);
        result = std::make_shared<const PlanResult>(KVCacheTransferPlanner::plan(
            src_layout, dst_layout, ShardLayoutFactory::tagsOf(*config_.topology), offset));
    }

    if (!result->ok()) {
        return result;
    }
    std::lock_guard<std::mutex> lock(plan_cache_mutex_);
    const auto                  cached = plan_cache_.find(key);
    if (cached != plan_cache_.end()) {
        return cached->second;
    }
    // A changing peer layout must not grow the scheduler's cache indefinitely.
    if (plan_cache_.size() >= kMaxPlanCacheEntries) {
        plan_cache_.erase(plan_cache_.begin());
    }
    auto [it, inserted] = plan_cache_.emplace(key, result);
    (void)inserted;
    return it->second;
}

ErrorResult<P2PBroadcastClient::RankRoutes>
P2PSchedulerDecodeRead::buildDecodeRankRoutes(const TransferPlan&              plan,
                                              KVCacheResource&                 resource,
                                              const std::pair<int, int>&       block_range,
                                              size_t                           worker_num,
                                              std::vector<PrefillRouteKeysPB>& prefill_route_keys) const {
    P2PBroadcastClient::RankRoutes rank_routes(worker_num);

    // Validate the complete identity/row pair before projecting a route or submitting any RPC.
    try {
        const auto& groups = resource.groupBlockIds();
        groups.validate();
        if (!config_.topology) {
            return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                             "decode route projection: missing transfer topology");
        }
        // StreamCacheResource initializes all coordinator rows, including the
        // draft pool, independently of the request's speculation flag.
        for (const auto& tag : config_.topology->groupTags()) {
            (void)groups.blockIds(tag);
        }
    } catch (const std::exception& e) {
        return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                         "decode route projection: invalid resource group identity: " + std::string(e.what()));
    }

    // logical_count 必须是**全序列**的 cache_keys 数量，不是 block_range 窗口长度：
    // prefill 侧不知道 decode 的 block_range（prefix 部分命中的结果），两侧若用不同的
    // count，include_final_key 与 tail_count 会算出不同的键，破坏键集包含契约。
    const size_t logical_count = resource.cacheKeys().size();
    if (block_range.first < 0 || block_range.second < -1 || static_cast<size_t>(block_range.first) > logical_count
        || (block_range.second > 0
            && static_cast<size_t>(block_range.second) > logical_count - static_cast<size_t>(block_range.first))) {
        return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                         "decode route projection: requested block window is out of range");
    }
    const size_t window_begin = static_cast<size_t>(block_range.first);
    const size_t window_end   = block_range.second > 0 ?
                                    std::min(logical_count, window_begin + static_cast<size_t>(block_range.second)) :
                                    logical_count;

    const auto layout = ShardLayoutFactory::fromTopology(*config_.topology,
                                                         config_.parallelism_config,
                                                         RoleType::DECODE,
                                                         config_.cache_key_tokens_per_block,
                                                         config_.local_full_page_rr);
    for (const auto& route : plan.routes) {
        if (route.dst_rank < 0 || static_cast<size_t>(route.dst_rank) >= worker_num
            || !layout.hasGroup(route.cache_tag)) {
            return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                             "Decode route has no destination worker or shared cache tag=" + route.cache_tag);
        }
        if (route.src_keys.logical_tail_count != 0 && window_end != logical_count) {
            return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                             "DSpARK draft window requires a read through the end of the prompt");
        }
    }
    for (size_t worker_rank = 0; worker_rank < worker_num; ++worker_rank) {
        for (const auto* route : plan.forDecodeRank(static_cast<int>(worker_rank))) {
            auto positions = KVCacheTransferPlanner::resolveKeys(route->src_keys, logical_count);
            // Target hits advance the range start. The private draft suffix
            // must still be transferred through the end of the prompt.
            if (route->src_keys.logical_tail_count == 0) {
                positions.erase(std::remove_if(positions.begin(),
                                               positions.end(),
                                               [&](size_t pos) { return pos < window_begin || pos >= window_end; }),
                                positions.end());
            }
            if (positions.empty()) {
                // 该 route 在本请求长度 / 窗口下解析为空是预期行为（两侧规则相同故一致判空）。
                continue;
            }
            const int cp_size = layout.physicalCpSize(route->cache_tag);
            // FULL PageRR resolves the logical key against this worker's local table.
            // Compact state slots remain identical on all Decode ranks.
            const int worker_cp_rank =
                layout.effectiveMapping(route->cache_tag) == CpBlockMappingMode::BLOCK_ROUND_ROBIN ?
                    layout.routeCpRank(static_cast<int>(worker_rank), route->cache_tag) :
                    0;
            TransferRoutePB pb;
            RouteCodec::encodeForDecode(*route, &pb);
            const auto append_buffer = [&](const std::shared_ptr<LayerCacheBuffer>& buffer) {
                auto* layer_block = pb.add_layer_blocks();
                layer_block->set_layer_id(buffer->getLayerId());
                layer_block->set_cache_tag(buffer->cacheTag());
                for (const auto& [key, block_id] : buffer->blockIdMap()) {
                    layer_block->add_cache_keys(key);
                    layer_block->add_block_ids(block_id);
                }
            };
            if (route->layers.empty()) {
                auto layer_buffers = LayerCacheBufferUtil::convertTagForRoute(resource,
                                                                              *config_.topology,
                                                                              route->cache_tag,
                                                                              positions,
                                                                              worker_cp_rank,
                                                                              cp_size,
                                                                              config_.cache_key_tokens_per_block,
                                                                              config_.decode_transfer_layer_end);
                if (!layer_buffers.ok()) {
                    return layer_buffers.status();
                }
                for (const auto& buffer : layer_buffers.value()) {
                    append_buffer(buffer);
                }
            } else {
                const auto& group = config_.topology->group(route->cache_tag);
                for (const auto& layer : route->layers) {
                    auto buffer = LayerCacheBufferUtil::convertLayerTagForRoute(resource,
                                                                                group,
                                                                                layer.dst_local_id,
                                                                                positions,
                                                                                worker_cp_rank,
                                                                                cp_size,
                                                                                config_.cache_key_tokens_per_block,
                                                                                /*shared_pp_block_table=*/true);
                    if (!buffer.ok()) {
                        return buffer.status();
                    }
                    append_buffer(buffer.value());
                }
            }
            if (!pb.layer_blocks().empty()) {
                if (route->filter_prefill_keys) {
                    // All layers on a route share the same logical slot projection.
                    auto& filter = prefill_route_keys.emplace_back();
                    filter.set_route_id(route->route_id);
                    *filter.mutable_cache_keys() = pb.layer_blocks(0).cache_keys();
                }
                rank_routes[worker_rank].push_back(std::move(pb));
            }
        }
    }
    return std::move(rank_routes);
}

void P2PSchedulerDecodeRead::stopChecker() {
    if (checker_) {
        checker_->stop();
    }
}

void P2PSchedulerDecodeRead::cancel(const std::shared_ptr<P2PConnectorAsyncReadContext>& context) {
    if (context) {
        // cancelRead reaches this from the stream-resource cleanup path; keep RPC
        // creation failures inside the scheduler instead of propagating them there.
        try {
            context->cancel(tp_broadcast_client_);
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING(
                "P2P async read cancel failed, unique_key: %s, error: %s", context->uniqueKey().c_str(), e.what());
        } catch (...) {
            RTP_LLM_LOG_WARNING("P2P async read cancel failed, unique_key: %s", context->uniqueKey().c_str());
        }
    }
}

P2PSchedulerDecodeRead::AsyncReadResult P2PSchedulerDecodeRead::asyncRead(const KVCacheResourcePtr&    resource,
                                                                          const std::shared_ptr<Meta>& meta,
                                                                          const std::pair<int, int>&   block_range,
                                                                          bool                         no_transfer) {
    if (!meta || !resource) {
        RTP_LLM_LOG_WARNING("asyncRead: meta or resource is null");
        return {nullptr, ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "meta or resource is null")};
    }

    // Extract routing from Meta::p2pRouting()
    auto routing = meta->p2pRouting();
    if (!routing.has_value()) {
        RTP_LLM_LOG_WARNING("asyncRead: meta->p2pRouting() returned nullopt");
        return {
            nullptr,
            ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "meta->p2pRouting() returned nullopt")};
    }

    // Enforce result-only handoff even for callers entering the scheduler directly.
    no_transfer = no_transfer || !routing->decode_needs_compute;

    const int64_t     request_id          = routing->request_id;
    const std::string unique_key          = routing->unique_key;
    const int64_t     request_deadline_ms = routing->deadline_ms;
    const int64_t     now_ms              = currentTimeMs();
    if (request_deadline_ms <= 0 || request_deadline_ms == std::numeric_limits<int64_t>::max()
        || now_ms >= request_deadline_ms) {
        RTP_LLM_LOG_WARNING("asyncRead: request deadline expired, unique_key: %s", unique_key.c_str());
        return {nullptr, ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "P2P request deadline expired")};
    }
    // READ registration and StartLoad stay live while Prefill produces KV.
    const int64_t transfer_deadline_ms = request_deadline_ms;
    const auto&   prefill_addr         = routing->prefill_addr;
    const int     prefill_tp_size      = routing->prefill_tp_size;
    const int     prefill_cp_size      = routing->prefill_cp_size;
    const bool    pipeline = config_.parallelism_config.pp_size > 1 || !routing->prefill_pipeline_layout.empty();

    if (unique_key.empty()) {
        RTP_LLM_LOG_WARNING("asyncRead: unique_key is empty");
        return {nullptr, ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "unique_key is empty")};
    }

    if (prefill_addr.first.empty() || prefill_addr.second == 0) {
        RTP_LLM_LOG_WARNING("asyncRead: prefill_ip is empty or prefill_port is 0");
        return {nullptr,
                ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                          "prefill_ip is empty or prefill_port is 0")};
    }

    auto collector                           = std::make_shared<P2PConnectorMetricsCollector>();
    collector->decode_schedule_start_time_us = currentTimeUs();
    // 早期失败不会创建 context，checker 无法接管上报，这里就地终结采样。
    auto report_early_failure = [&](const ErrorInfo& error) -> AsyncReadResult {
        collector->decode_schedule_success            = false;
        collector->decode_schedule_total_cost_time_us = currentTimeUs() - collector->decode_schedule_start_time_us;
        if (metrics_reporter_) {
            metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, collector.get());
        }
        return {nullptr, error};
    };
    if (!no_transfer && !config_.topology) {
        return report_early_failure(
            ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED, "cache topology is null"));
    }
    // 编排层：计算传输计划并投影成每个 worker 的 route 列表。route 现在**驱动执行**，
    // §2.1 那条「两侧 CP 必须相等」的硬拒因此删除 —— 非对称 CP 由 planner 的白名单
    // （dst.cpSize() ∈ {1, src.cpSize()}）判定，不再由这里一刀切。
    P2PBroadcastClient::RankRoutes  rank_routes;
    std::vector<int>                active_route_ids;
    std::vector<PrefillRouteKeysPB> prefill_route_keys;
    uint64_t                        plan_digest = 0;
    const size_t                    worker_num  = config_.worker_grpc_addrs.size();
    if (!no_transfer) {
        const auto& pc = config_.parallelism_config;
        if (worker_num == 0
            || (pipeline
                && (config_.worker_addrs.size() != worker_num
                    || worker_num != static_cast<size_t>(pc.pp_size * pc.tp_size)))) {
            return report_early_failure(
                ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED, "invalid Decode worker list"));
        }
        const auto plan_start_us = currentTimeUs();
        auto       plan = planFor(prefill_tp_size, prefill_cp_size, unique_key, routing->prefill_pipeline_layout);
        collector->decode_schedule_plan_cost_time_us = currentTimeUs() - plan_start_us;
        if (!plan->ok()) {
            RTP_LLM_LOG_WARNING("asyncRead: transfer plan failed, unique_key=%s, error=%s",
                                unique_key.c_str(),
                                plan->error.ToString().c_str());
            return report_early_failure(plan->error);
        }
        plan_digest = plan->plan.digest();
        auto routes = buildDecodeRankRoutes(plan->plan, *resource, block_range, worker_num, prefill_route_keys);
        collector->decode_schedule_plan_cost_time_us = currentTimeUs() - plan_start_us;
        if (!routes.ok()) {
            RTP_LLM_LOG_WARNING("asyncRead: route projection failed, unique_key=%s, error=%s",
                                unique_key.c_str(),
                                routes.status().ToString().c_str());
            return report_early_failure(routes.status());
        }
        rank_routes = std::move(routes.value());
        static const bool trace_reads = autil::EnvUtil::getEnv("RTP_LLM_TRACE_P2P_READS", false);
        RTP_LLM_LOG(trace_reads ? alog::LOG_LEVEL_INFO : alog::LOG_LEVEL_DEBUG,
                    "P2P Decode READ plan, unique_key=%s plan_us=%ld",
                          unique_key.c_str(),
                          collector->decode_schedule_plan_cost_time_us.load());

        std::set<int> active_route_id_set;
        for (const auto& worker_routes : rank_routes) {
            for (const auto& route : worker_routes) {
                active_route_id_set.insert(route.route_id());
            }
        }
        active_route_ids.assign(active_route_id_set.begin(), active_route_id_set.end());

        const bool all_routes_empty =
            std::all_of(rank_routes.begin(), rank_routes.end(), [](const auto& routes) { return routes.empty(); });
        if (all_routes_empty) {
            RTP_LLM_LOG_WARNING("asyncRead: transfer plan resolved to no routes for any worker, unique_key=%s",
                                unique_key.c_str());
            return report_early_failure(ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                                                  "transfer plan resolved to no routes"));
        }
    }

    auto async_context = std::make_shared<P2PConnectorAsyncReadContext>(resource,
                                                                        unique_key,
                                                                        collector,
                                                                        config_.p2p_lease_query_timeout_ms,
                                                                        no_transfer,
                                                                        request_deadline_ms,
                                                                        transfer_deadline_ms);

    const auto enqueue_time_us = currentTimeUs();
    static const bool trace_handoff = autil::EnvUtil::getEnv("RTP_LLM_TRACE_DSPARK_STALL", false);
    if (trace_handoff) {
        RTP_LLM_LOG_INFO("M4_PD_HANDOFF request_id=%ld now_us=%ld plan_us=%ld phase=read_kickoff_submit",
                         request_id, enqueue_time_us, collector->decode_schedule_plan_cost_time_us.load());
    }
    auto       submit_result   = async_read_pool_->pushTask(
        [this,
         request_id,
         prefill_ip   = prefill_addr.first,
         prefill_port = prefill_addr.second,
         unique_key,
         request_deadline_ms,
         transfer_deadline_ms,
         rank_routes        = std::move(rank_routes),
         active_route_ids   = std::move(active_route_ids),
         prefill_route_keys = std::move(prefill_route_keys),
         plan_digest,
         collector,
         async_context,
         prefill_tp_size,
         no_transfer,
         pipeline,
         enqueue_time_us]() mutable {
            const auto now_us = currentTimeUs();
            collector->decode_schedule_kickoff_queue_time_us = now_us - enqueue_time_us;
            if (trace_handoff) {
                RTP_LLM_LOG_INFO("M4_PD_HANDOFF request_id=%ld now_us=%ld queue_us=%ld phase=read_kickoff_begin",
                                 request_id, now_us, now_us - enqueue_time_us);
            }
            if (async_context->expireTransferDeadlineIfNeeded() || !async_context->beginKickoff()) {
                return;
            }

            try {
                auto async_calls = startAsyncReadCalls(request_id,
                                                       prefill_ip,
                                                       prefill_port,
                                                       unique_key,
                                                       request_deadline_ms,
                                                       transfer_deadline_ms,
                                                       collector,
                                                       *async_context,
                                                       prefill_tp_size,
                                                       no_transfer,
                                                       std::move(rank_routes),
                                                       std::move(active_route_ids),
                                                       plan_digest,
                                                       pipeline,
                                                       prefill_route_keys);
                if (!async_calls) {
                    return;
                }

                const bool cancel_requested =
                    async_context->setCallResults(async_calls->tp_sync_result, async_calls->server_call_result);
                if (cancel_requested) {
                    // cancel() can rethrow an RPC-creation failure; contain it here so it
                    // cannot escape the pool thread. The CQ will schedule any needed retry.
                    try {
                        async_context->cancel(tp_broadcast_client_);
                    } catch (const std::exception& e) {
                        RTP_LLM_LOG_WARNING("P2P async read kickoff cancel failed, unique_key: %s, error: %s",
                                            unique_key.c_str(),
                                            e.what());
                    } catch (...) {
                        RTP_LLM_LOG_WARNING("P2P async read kickoff cancel failed, unique_key: %s", unique_key.c_str());
                    }
                }
            } catch (const std::exception& error) {
                async_context->markKickoffUnconfirmed(
                    {ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                     std::string("P2P kickoff failed after possible RPC dispatch: ") + error.what()});
            } catch (...) {
                async_context->markKickoffUnconfirmed({ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                                                       "P2P kickoff failed after possible RPC dispatch"});
            }
        },
        /*isBlocked=*/false,
        /*executeWhenFail=*/false);
    if (submit_result != autil::ThreadPoolBase::ERROR_NONE) {
        return report_early_failure(ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                                              "failed to submit P2P async read kickoff task"));
    }

    // addContext only publishes the pending context. The potentially slow RPC
    // kickoff runs in async_read_pool_ and never holds async_contexts_mutex_.
    const int64_t add_context_start_us = currentTimeUs();
    checker_->addContext(async_context);
    const int64_t add_context_cost_us = currentTimeUs() - add_context_start_us;
    if (add_context_cost_us >= 100000) {
        RTP_LLM_LOG_WARNING("[PD-DIAG] P2PSchedulerDecodeRead::asyncRead slow addContext, "
                            "unique_key=%s, cost_us=%ld",
                            unique_key.c_str(),
                            add_context_cost_us);
    }

    return {async_context, ErrorInfo::OkStatus()};
}

std::optional<P2PSchedulerDecodeRead::AsyncReadCallResults>
P2PSchedulerDecodeRead::startAsyncReadCalls(int64_t                                              request_id,
                                            const std::string&                                   prefill_ip,
                                            uint32_t                                             prefill_port,
                                            const std::string&                                   unique_key,
                                            int64_t                                              request_deadline_ms,
                                            int64_t                                              transfer_deadline_ms,
                                            const std::shared_ptr<P2PConnectorMetricsCollector>& collector,
                                            P2PConnectorAsyncReadContext&                        context,
                                            int                                                  prefill_tp_size,
                                            bool                                                 no_transfer,
                                            P2PBroadcastClient::RankRoutes                       rank_routes,
                                            std::vector<int>                                     active_route_ids,
                                            uint64_t                                             plan_digest,
                                            bool                                                 pipeline,
                                            const std::vector<PrefillRouteKeysPB>&               prefill_route_keys) {

    const int64_t entry_us = currentTimeUs();
    RTP_LLM_LOG_DEBUG("[PD-DIAG] startAsyncReadCalls entry, unique_key=%s, prefill=%s:%u, timestamp_us=%ld",
                      unique_key.c_str(),
                      prefill_ip.c_str(),
                      prefill_port,
                      entry_us);

    // Measure dynamic Prefill RPC submission separately from fixed-peer READ
    // dispatch. Fixed worker channels are pinned at init; a first Prefill
    // channel creation can still delay kickoff publication. Cancellation must
    // progress on the independent control pool during that delay.
    const int64_t server_load_start_us               = currentTimeUs();
    auto          server_call_result                 = server_caller_->load(request_id,
                                                   prefill_ip,
                                                   prefill_port,
                                                   unique_key,
                                                   request_deadline_ms,
                                                   transfer_deadline_ms,
                                                   config_.load_cache_timeout_ms,
                                                   no_transfer,
                                                   plan_digest,
                                                   active_route_ids,
                                                   pipeline && !no_transfer ? config_.pipeline_layout : std::string{},
                                                   prefill_route_keys);
    const int64_t server_load_cost_us                = currentTimeUs() - server_load_start_us;
    collector->decode_schedule_server_submit_time_us = server_load_cost_us;
    if (server_load_cost_us >= 100000) {
        RTP_LLM_LOG_WARNING("[PD-DIAG] startAsyncReadCalls slow server_caller->load, "
                            "unique_key=%s, prefill=%s:%u, cost_us=%ld",
                            unique_key.c_str(),
                            prefill_ip.c_str(),
                            prefill_port,
                            server_load_cost_us);
    }
    if (!server_call_result) {
        RTP_LLM_LOG_WARNING("asyncRead: server_caller load failed, unique_key: %s", unique_key.c_str());
        collector->decode_schedule_success = false;
        context.markStartFailed({ErrorCode::P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED,
                                 "server_caller load failed: failed to start async StartLoad RPC to prefill"});
        return std::nullopt;
    }

    const int64_t                               broadcast_start_us = currentTimeUs();
    std::shared_ptr<P2PBroadcastClient::Result> tp_sync_result;
    // A Prefill channel may have stalled past the local deadline. Bind its
    // result for cancellation, but skip the Decode READ dispatch.
    const bool skip_read = context.expireTransferDeadlineIfNeeded() || context.cancelRequested() || no_transfer;
    if (skip_read) {
        tp_sync_result = std::make_shared<P2PBroadcastClient::Result>(unique_key);
    } else {
        P2PBroadcastClient::BroadcastParams params;
        params.request_id          = request_id;
        params.unique_key          = unique_key;
        params.deadline_ms         = transfer_deadline_ms;
        params.request_deadline_ms = request_deadline_ms;
        params.type                = P2PConnectorBroadcastType::READ;
        params.routes              = std::move(rank_routes);
        params.plan_digest         = plan_digest;
        params.is_cancelled        = [&context] { return context.cancelRequested(); };
        tp_sync_result             = tp_broadcast_client_->broadcast(std::move(params));
    }
    const int64_t broadcast_cost_us = currentTimeUs() - broadcast_start_us;
    if (!skip_read) {
        collector->decode_schedule_broadcast_submit_time_us = broadcast_cost_us;
    }
    if (broadcast_cost_us >= 100000) {
        RTP_LLM_LOG_WARNING(
            "[PD-DIAG] startAsyncReadCalls slow tp_broadcast_client->broadcast, unique_key=%s, cost_us=%ld",
            unique_key.c_str(),
            broadcast_cost_us);
    }
    if (!tp_sync_result) {
        collector->decode_schedule_success = false;
        RTP_LLM_LOG_WARNING("asyncRead: broadcast failed");
        server_call_result->cancel();
        context.markKickoffUnconfirmed(
            {ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "failed to submit Decode READ broadcast"});
        return std::nullopt;
    }

    const int64_t total_cost_us = currentTimeUs() - entry_us;
    if (total_cost_us >= 100000) {
        RTP_LLM_LOG_WARNING(
            "[PD-DIAG] startAsyncReadCalls slow total, unique_key=%s, total_us=%ld, server_load_us=%ld, broadcast_us=%ld",
            unique_key.c_str(),
            total_cost_us,
            server_load_cost_us,
            broadcast_cost_us);
    }
    return AsyncReadCallResults{server_call_result, tp_sync_result};
}

}  // namespace rtp_llm
