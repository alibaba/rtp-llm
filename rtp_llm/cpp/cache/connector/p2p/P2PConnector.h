#pragma once

#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverter.h"
#include <c10/core/Event.h>
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include <grpc++/grpc++.h>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rtp_llm {

class Meta;
class ErrorInfo;
class P2PConnectorPrefill;
class P2PConnectorDecode;
class P2PConnectorResourceStore;

/**
 * Q: 如何保证kvcache不被写坏
 * A: Prefill rank 0 的 processRead 在所有 worker 执行完成之前持有请求级 kv_cache 资源。如果等待 worker 超时或
 * RPC 失败，应先终止仍可能访问源地址的传输，再释放该请求级资源。
 * Q: 超时处理
 * A:
 * 每个stream都会有自己的超时，worker的实现逻辑中会尽量保证在超时后尽快终止后续的可能操作，以尽快完成资源释放，但是不保证一定能在deadline之前完成操作.
 */
class P2PConnector {
public:
    P2PConnector(P2PConnectorConfig                          config,
                 const std::shared_ptr<LayerBlockConverter>& layer_block_converter,
                 const kmonitor::MetricsReporterPtr&         metrics_reporter);
    ~P2PConnector();

public:
    struct PullCachedBlocksRequest {
        int64_t               request_id = 0;
        std::string           unique_key;
        std::string           peer_ip;
        uint32_t              peer_rpc_port        = 0;
        int                   peer_tp_size         = 1;
        int                   peer_cp_size         = 1;
        RoleType              peer_role            = RoleType::PDFUSION;
        int64_t               deadline_ms          = 0;
        int                   start_block_index    = 0;
        int                   block_num            = -1;
        bool                  require_first_token  = false;
        bool                  decode_needs_compute = true;
        KVCacheResourcePtr    resource;
        std::shared_ptr<Meta> meta;
    };

    bool init();
    void stop();

    bool isBidirectional() const {
        return prefill_ != nullptr && decode_ != nullptr;
    }

    // Expose the Prefill resource store for integration and testing.
    std::shared_ptr<P2PConnectorResourceStore> streamStore() const;

public:
    std::shared_ptr<AsyncContext> asyncRead(const KVCacheResourcePtr&    resource,
                                            const std::shared_ptr<Meta>& meta,
                                            int                          start_read_block_index,
                                            int                          read_block_num);

    /// Publish request/prefix KV+Linear resource explicitly on the exporter side
    /// (required when RoleType::PDFUSION acts as both exporter and puller).
    std::shared_ptr<AsyncContext> publishResource(const KVCacheResourcePtr&    resource,
                                                  const std::shared_ptr<Meta>& meta);

    /// Publish resident KV+Linear layers + resource handle in one stateless call.
    std::shared_ptr<AsyncContext> publishCachedResource(const KVCacheResourcePtr&          resource,
                                                        const std::shared_ptr<Meta>&       meta,
                                                        const std::shared_ptr<c10::Event>& ready_event = nullptr);

    /// Stateless peer block pull for live/prefix Full KV + Linear tail migration.
    std::shared_ptr<AsyncContext> pullCachedBlocks(const PullCachedBlocksRequest& request);

    void finishP2PPublication(int64_t request_id, int64_t deadline_ms, int64_t clock_offset_ms);
    bool rejectLayer(int64_t request_id, int64_t deadline_ms, int64_t clock_offset_ms, const ErrorInfo& error);
    bool writeByLayerTag(int                                layer_id,
                         const std::string&                 tag,
                         const KVCacheResourcePtr&          resource,
                         int64_t                            request_id,
                         const std::shared_ptr<c10::Event>& event,
                         int64_t                            deadline_ms,
                         int64_t                            deadline_clock_offset_ms,
                         int                                  chunk_id = 0);

public:
    void handleRead(const P2PConnectorStartLoadRequestPB& request,
                    P2PConnectorStartLoadResponsePB&      response,
                    std::function<bool()>                 is_cancelled = nullptr);

    bool executeFunction(const FunctionRequestPB& request, FunctionResponsePB& response);
    void cancelRead(const std::shared_ptr<AsyncContext>& context);

private:
    const P2PConnectorConfig             config_;
    std::shared_ptr<LayerBlockConverter> layer_block_converter_;
    kmonitor::MetricsReporterPtr         metrics_reporter_;

    std::unique_ptr<P2PConnectorPrefill> prefill_;
    std::unique_ptr<P2PConnectorDecode>  decode_;
};

}  // namespace rtp_llm
