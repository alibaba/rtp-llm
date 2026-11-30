#pragma once

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/connector/Meta.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/KVCacheTransferPlanner.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorAsyncContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PBroadcastClient.h"
#include "rtp_llm/cpp/cache/connector/p2p/DecodeLoadHelper.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorMetrics.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <tuple>
#include <vector>

namespace autil {
class LockFreeThreadPool;
}

namespace rtp_llm {

class P2PSchedulerDecodeRead {
public:
    struct AsyncReadResult {
        std::shared_ptr<P2PConnectorAsyncReadContext> context;
        ErrorInfo                                     error_info;

        bool ok() const {
            return error_info.ok();
        }
    };

    P2PSchedulerDecodeRead(P2PConnectorSchedulerConfig                config,
                                const kmonitor::MetricsReporterPtr&        metrics_reporter,
                                const std::shared_ptr<P2PBroadcastClient>& tp_broadcast_client);
    ~P2PSchedulerDecodeRead();

public:
    bool init(const std::string& process_id);
    void stopChecker();

    // asyncRead from Meta (extracts routing from Meta::p2pRouting())
    AsyncReadResult asyncRead(const KVCacheResourcePtr&       resource,
                              const std::shared_ptr<Meta>&    meta,
                              const std::pair<int, int>&      block_range,
                              bool                           no_transfer = false);
    void cancel(const std::shared_ptr<P2PConnectorAsyncReadContext>& context);

private:
    struct AsyncReadCallResults {
        std::shared_ptr<DecodeLoadHelper::Result>  server_call_result;
        std::shared_ptr<P2PBroadcastClient::Result> tp_sync_result;
    };

    std::optional<AsyncReadCallResults>
    startAsyncReadCalls(int64_t                                              request_id,
                        const std::string&                                   prefill_ip,
                        uint32_t                                             prefill_port,
                        const std::string&                                   unique_key,
                        int64_t                                              request_deadline_ms,
                        int64_t                                              transfer_deadline_ms,
                        const std::shared_ptr<P2PConnectorMetricsCollector>& collector,
                        P2PConnectorAsyncReadContext&                        context,
                        int                                                  prefill_tp_size           = 0,
                        bool                                                 no_transfer               = false,
                        P2PBroadcastClient::RankRoutes                       rank_routes               = {},
                        std::vector<int>                                     active_route_ids          = {},
                        uint64_t                                             plan_digest               = 0,
                        bool                                                 pipeline                  = false,
                        const std::vector<PrefillRouteKeysPB>&               prefill_route_keys        = {},
                        bool                                                 allow_missing_first_token = false);

    /// @brief 按两侧布局和有界副本偏移缓存计划，避免跨 Decode DP 固定选中同一源。
    std::shared_ptr<const PlanResult> planFor(int                     prefill_tp_size,
                                              int                     prefill_cp_size,
                                              const std::string&      unique_key,
                                              const std::string&      prefill_pipeline_layout = {},
                                              std::optional<RoleType> peer_role               = std::nullopt);

    /// @brief 把 plan 投影成「每个 decode worker 的 route 列表 + 具体 block」。
    ///
    /// rank0 自己解析键规则（resolveKeys），因此 decode worker 是纯执行器、不重新推导键集。
    /// logical_count 恒取全序列 cache_keys 数量；block_range 只作为额外的窗口裁剪叠加在
    /// resolveKeys 结果之上 —— prefill 侧不知道 block_range，若两侧用不同的 count，
    /// include_final_key 与 tail_count 会算出不同的键。
    ErrorResult<P2PBroadcastClient::RankRoutes>
    buildDecodeRankRoutes(const TransferPlan&              plan,
                          KVCacheResource&                 resource,
                          const std::pair<int, int>&       block_range,
                          size_t                           worker_num,
                          std::vector<PrefillRouteKeysPB>& prefill_route_keys) const;

private:
    const P2PConnectorSchedulerConfig                    config_;
    // 每种布局最多 prefill_tp_size 个偏移，不能按 unique_key 无界缓存。
    mutable std::mutex plan_cache_mutex_;
    std::map<std::tuple<int, int, size_t, std::string, int>, std::shared_ptr<const PlanResult>> plan_cache_;
    kmonitor::MetricsReporterPtr                         metrics_reporter_;
    std::shared_ptr<P2PBroadcastClient>                  tp_broadcast_client_;
    std::shared_ptr<DecodeLoadHelper>                   server_caller_;
    std::shared_ptr<P2PConnectorAsyncReadContextChecker> checker_;
    std::shared_ptr<autil::LockFreeThreadPool>           async_read_pool_;
    std::shared_ptr<autil::LockFreeThreadPool>           control_pool_;
};

}  // namespace rtp_llm
