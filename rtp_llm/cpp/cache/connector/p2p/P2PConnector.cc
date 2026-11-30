#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <limits>
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"

#include "rtp_llm/cpp/cache/connector/Meta.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorDecode.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorPrefill.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include <utility>

namespace rtp_llm {

P2PConnector::P2PConnector(P2PConnectorConfig                          config,
                           const std::shared_ptr<LayerBlockConverter>& layer_block_converter,
                           const kmonitor::MetricsReporterPtr&         metrics_reporter):
    config_(std::move(config)), layer_block_converter_(layer_block_converter), metrics_reporter_(metrics_reporter) {}

P2PConnector::~P2PConnector() = default;

void P2PConnector::stop() {
    if (prefill_) {
        prefill_->stop();
    }
    if (decode_) {
        decode_->stopMetricsReporter();
    }
}

bool P2PConnector::init() {
    const auto& scheduler = config_.scheduler_config;
    if (scheduler.load_cache_timeout_ms <= 0
        || scheduler.load_cache_timeout_ms > std::numeric_limits<int32_t>::max()) {
        RTP_LLM_LOG_ERROR("init failed: load_cache_timeout_ms must be in (0, INT32_MAX]");
        return false;
    }
    if (scheduler.p2p_cancel_broadcast_timeout_ms <= 0) {
        RTP_LLM_LOG_ERROR("init failed: p2p_cancel_broadcast_timeout_ms must be positive");
        return false;
    }
    if ((config_.role_type == RoleType::DECODE || config_.role_type == RoleType::PDFUSION)
        && scheduler.p2p_lease_query_timeout_ms <= 0) {
        RTP_LLM_LOG_ERROR("init failed: p2p_lease_query_timeout_ms must be positive on Decode/PDFusion");
        return false;
    }
    if (config_.role_type == RoleType::PREFILL) {
        prefill_ = std::make_unique<P2PConnectorPrefill>(config_, layer_block_converter_, metrics_reporter_);
        if (!prefill_->init()) {
            RTP_LLM_LOG_ERROR("init failed: prefill connector init failed");
            return false;
        }
        return true;
    }

    if (config_.role_type == RoleType::DECODE) {
        decode_ = std::make_unique<P2PConnectorDecode>(config_, layer_block_converter_, metrics_reporter_);
        if (!decode_->init()) {
            RTP_LLM_LOG_ERROR("init failed: decode connector init failed");
            return false;
        }
        return true;
    }

    if (config_.role_type == RoleType::PDFUSION) {
        prefill_ = std::make_unique<P2PConnectorPrefill>(config_, layer_block_converter_, metrics_reporter_);
        if (!prefill_->init()) {
            RTP_LLM_LOG_ERROR("init failed: pdfusion exporter (prefill) connector init failed");
            prefill_.reset();
            return false;
        }
        decode_ = std::make_unique<P2PConnectorDecode>(config_, layer_block_converter_, metrics_reporter_);
        if (!decode_->init()) {
            RTP_LLM_LOG_ERROR("init failed: pdfusion puller (decode) connector init failed");
            decode_.reset();
            prefill_.reset();
            return false;
        }
        return true;
    }

    RTP_LLM_LOG_ERROR("init failed: unsupported role type %d", config_.role_type);
    return false;
}

namespace {

class MigrationPullMeta final: public Meta {
public:
    MigrationPullMeta(std::string unique_key, P2PRoutingContext routing):
        unique_key_(std::move(unique_key)), trace_id_("migrate_" + unique_key_), routing_(std::move(routing)) {}

    bool enableMemoryCache() const override {
        return false;
    }
    bool enableRemoteCache() const override {
        return false;
    }
    const std::string& trace_id() const override {
        return trace_id_;
    }
    const std::string& unique_id() const override {
        return unique_key_;
    }
    const std::vector<int64_t>& tokens() const override {
        static const std::vector<int64_t> kEmpty;
        return kEmpty;
    }
    std::optional<P2PRoutingContext> p2pRouting() const override {
        return routing_;
    }

private:
    std::string       unique_key_;
    std::string       trace_id_;
    P2PRoutingContext routing_;
};

}  // namespace

std::shared_ptr<P2PConnectorResourceStore> P2PConnector::streamStore() const {
    return prefill_ ? prefill_->resourceStore() : nullptr;
}

std::shared_ptr<AsyncContext> P2PConnector::asyncRead(const KVCacheResourcePtr&    resource,
                                                      const std::shared_ptr<Meta>& meta,
                                                      int                          start_read_block_index,
                                                      int                          read_block_num) {
    if (config_.role_type == RoleType::PDFUSION) {
        const auto routing = meta ? meta->p2pRouting() : std::nullopt;
        if (routing && !routing->prefill_addr.first.empty() && decode_) {
            return decode_->read(resource, meta, start_read_block_index, read_block_num);
        }
        if (prefill_) {
            return prefill_->registerResource(resource, meta);
        }
    }
    if (prefill_) {
        return prefill_->registerResource(resource, meta);
    }
    if (decode_) {
        return decode_->read(resource, meta, start_read_block_index, read_block_num);
    }
    RTP_LLM_LOG_WARNING("asyncRead failed, connector not initialized");
    return nullptr;
}

std::shared_ptr<AsyncContext> P2PConnector::publishResource(const KVCacheResourcePtr&    resource,
                                                            const std::shared_ptr<Meta>& meta) {
    if (!prefill_) {
        RTP_LLM_LOG_WARNING("publishResource failed, exporter (prefill_) is not initialized");
        return nullptr;
    }
    return prefill_->registerResource(resource, meta);
}

std::shared_ptr<AsyncContext> P2PConnector::publishCachedResource(const KVCacheResourcePtr&          resource,
                                                                  const std::shared_ptr<Meta>&       meta,
                                                                  const std::shared_ptr<c10::Event>& ready_event) {
    if (!prefill_) {
        RTP_LLM_LOG_WARNING("publishCachedResource failed, exporter (prefill_) is not initialized");
        return nullptr;
    }
    return prefill_->publishCachedResource(resource, meta, ready_event);
}

std::shared_ptr<AsyncContext> P2PConnector::pullCachedBlocks(const PullCachedBlocksRequest& request) {
    if (!decode_) {
        RTP_LLM_LOG_WARNING("pullCachedBlocks failed, puller (decode_) is not initialized");
        return nullptr;
    }
    if (!request.resource) {
        RTP_LLM_LOG_WARNING("pullCachedBlocks failed, resource is null");
        return nullptr;
    }
    if (request.meta) {
        return decode_->read(request.resource, request.meta, request.start_block_index, request.block_num);
    }
    if (request.unique_key.empty() || request.peer_ip.empty() || request.peer_rpc_port == 0) {
        RTP_LLM_LOG_WARNING("pullCachedBlocks failed, invalid unique_key or peer endpoint (%s:%u)",
                            request.peer_ip.c_str(),
                            request.peer_rpc_port);
        return nullptr;
    }
    Meta::P2PRoutingContext routing;
    routing.request_id           = request.request_id;
    routing.unique_key           = request.unique_key;
    routing.deadline_ms          = request.deadline_ms > 0 ?
                                       request.deadline_ms :
                                       currentTimeMs() + config_.scheduler_config.load_cache_timeout_ms;
    routing.prefill_addr         = {request.peer_ip, request.peer_rpc_port};
    routing.prefill_tp_size      = request.peer_tp_size;
    routing.prefill_cp_size      = request.peer_cp_size;
    routing.decode_needs_compute = request.decode_needs_compute;
    routing.require_first_token  = request.require_first_token;
    routing.peer_role            = request.peer_role;
    auto pull_meta               = std::make_shared<MigrationPullMeta>(request.unique_key, std::move(routing));
    return decode_->read(request.resource, pull_meta, request.start_block_index, request.block_num);
}

void P2PConnector::cancelRead(const std::shared_ptr<AsyncContext>& context) {
    if (decode_) {
        decode_->cancelRead(context);
    }
}

void P2PConnector::finishP2PPublication(int64_t request_id, int64_t deadline_ms, int64_t clock_offset_ms) {
    if (prefill_) {
        prefill_->finishP2PPublication(request_id, deadline_ms, clock_offset_ms);
    }
}

bool P2PConnector::rejectLayer(int64_t          request_id,
                               int64_t          deadline_ms,
                               int64_t          clock_offset_ms,
                               const ErrorInfo& error) {
    return prefill_ && prefill_->rejectLayer(request_id, deadline_ms, clock_offset_ms, error);
}

bool P2PConnector::writeByLayerTag(int                                layer_id,
                                   const std::string&                 tag,
                                   const KVCacheResourcePtr&          resource,
                                   int64_t                            request_id,
                                   const std::shared_ptr<c10::Event>& event,
                                   int64_t                            deadline_ms,
                                   int64_t                            deadline_clock_offset_ms,
                                   int                                  chunk_id) {
    return prefill_ ? prefill_->writeByLayerTag(
                          layer_id, tag, resource, request_id, event, deadline_ms, deadline_clock_offset_ms, chunk_id) :
                      false;
}

void P2PConnector::handleRead(const P2PConnectorStartLoadRequestPB& request,
                              P2PConnectorStartLoadResponsePB&      response,
                              std::function<bool()>                 is_cancelled) {
    if (!prefill_) {
        RTP_LLM_LOG_WARNING("handleRead failed, Prefill connector is not initialized");
        response.set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
        response.set_error_message("Prefill connector is not initialized");
        return;
    }
    prefill_->processRead(request, response, std::move(is_cancelled));
}

namespace {

void setP2PResponse(FunctionResponsePB& response, const ErrorInfo& error_info) {
    auto* p2p_response = response.mutable_p2p_response();
    if (error_info.hasError()) {
        p2p_response->set_error_code(transErrorCodeToRPC(error_info.code()));
        p2p_response->set_error_message(error_info.ToString());
    } else {
        p2p_response->set_error_code(ErrorCodePB::NONE_ERROR);
        p2p_response->set_error_message("");
    }
}

}  // namespace

bool P2PConnector::executeFunction(const FunctionRequestPB& request, FunctionResponsePB& response) {
    if (!prefill_ && !decode_) {
        RTP_LLM_LOG_WARNING("executeFunction failed, connector not initialized");
        return false;
    }

    if (!request.has_p2p_request()) {
        RTP_LLM_LOG_WARNING("executeFunction failed, no p2p_request in FunctionRequestPB");
        return false;
    }

    const auto& p2p_request = request.p2p_request();
    int64_t     request_id  = p2p_request.request_id();
    std::string unique_key  = p2p_request.unique_key();
    int64_t     deadline_ms = p2p_request.deadline_ms();

    const auto reject_role = [&response, &p2p_request]() {
        ErrorInfo error_info(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                             "P2P request type does not match connector role: "
                                 + std::to_string(p2p_request.type()));
        setP2PResponse(response, error_info);
        return false;
    };

    const auto type = p2p_request.type();
    if (type == P2PConnectorBroadcastType::READ || type == P2PConnectorBroadcastType::HANDLE_READ
        || type == P2PConnectorBroadcastType::HANDLE_READ_NO_TRANSFER) {
        const auto request_deadline_ms = p2p_request.request_deadline_ms();
        if (request_deadline_ms <= 0 || request_deadline_ms == std::numeric_limits<int64_t>::max()
            || deadline_ms <= 0 || deadline_ms > request_deadline_ms) {
            setP2PResponse(response, ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "invalid or expired P2P deadlines"));
            return false;
        }
    }

    if (type == P2PConnectorBroadcastType::READ || type == P2PConnectorBroadcastType::HANDLE_READ
        || type == P2PConnectorBroadcastType::HANDLE_READ_NO_TRANSFER) {
        const auto timeout_ms = p2p_request.transfer_timeout_ms();
        const auto now_ms     = currentTimeMs();
        if (timeout_ms <= 0 || timeout_ms > std::numeric_limits<int32_t>::max()
            || now_ms >= std::numeric_limits<int64_t>::max() - timeout_ms) {
            setP2PResponse(response, ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "invalid or expired P2P deadlines"));
            return false;
        }
        deadline_ms = now_ms + timeout_ms;
    }

    switch (p2p_request.type()) {
        case P2PConnectorBroadcastType::HANDLE_READ:
            return prefill_ ?
                       prefill_->processReadPerRank(request_id, unique_key, deadline_ms, p2p_request, response) :
                       reject_role();
        case P2PConnectorBroadcastType::HANDLE_READ_NO_TRANSFER:
            return prefill_ ?
                       prefill_->processNoTransferPerRank(
                           request_id, unique_key, deadline_ms, p2p_request, response) :
                       reject_role();
        case P2PConnectorBroadcastType::READ:
            return decode_ ? decode_->readPerRank(request_id, unique_key, deadline_ms, p2p_request, response) :
                             reject_role();
        case P2PConnectorBroadcastType::CANCEL_READ: {
            // Retention is local bookkeeping, never proof that physical reads stopped.
            const auto now_ms    = currentTimeMs();
            const auto budget_ms = p2p_request.cancel_retention_ms();
            const auto local_deadline_ms =
                budget_ms > 0 && budget_ms < std::numeric_limits<int64_t>::max() - now_ms ? now_ms + budget_ms : 0;
            return decode_ ? decode_->cancelReadPerRank(unique_key, local_deadline_ms, response) : reject_role();
        }
        case P2PConnectorBroadcastType::CANCEL_HANDLE_READ:
            return prefill_ ?
                       prefill_->cancelProcessReadPerRank(request_id,
                                                          unique_key,
                                                          deadline_ms,
                                                          p2p_request.request_deadline_ms(),
                                                          response) :
                       reject_role();
        case P2PConnectorBroadcastType::QUERY_LEASE_STATUS:
            return decode_ ? decode_->queryLeaseStatusPerRank(unique_key, response) : reject_role();
        default:
            RTP_LLM_LOG_WARNING("executeFunction failed, unsupported p2p_request type %d", p2p_request.type());
            auto* p2p_response = response.mutable_p2p_response();
            p2p_response->set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED));
            p2p_response->set_error_message("unsupported p2p_request type");
            return false;
    }
}

}  // namespace rtp_llm
