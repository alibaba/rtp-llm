#include "rtp_llm/cpp/cache/connector/p2p/plan/ShardLayoutFactory.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorDecode.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerDecodeWrite.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerDecodeWrite.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"

#include "rtp_llm/cpp/cache/connector/Meta.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBuffer.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PBroadcastClient.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorAsyncContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorBackend.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerDecodeRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerDecodeRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/RouteCodec.h"
#include "rtp_llm/cpp/metrics/RpcFailureMetrics.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "autil/NetUtil.h"
#include <algorithm>
#include <limits>
#include <set>
#include <unistd.h>
#include <utility>

namespace rtp_llm {

P2PConnectorDecode::P2PConnectorDecode(P2PConnectorConfig                          config,
                                       const std::shared_ptr<LayerBlockConverter>& layer_block_converter,
                                       const kmonitor::MetricsReporterPtr&         metrics_reporter):
    config_(std::move(config)),
    layer_block_converter_(layer_block_converter),
    metrics_reporter_(metrics_reporter) {}

P2PConnectorDecode::~P2PConnectorDecode() = default;

void P2PConnectorDecode::stopMetricsReporter() {
    if (read_worker_) {
        read_worker_->stopMetricsReporter();
    }
}

bool P2PConnectorDecode::init() {
    if (config_.tp_rank == 0) {
        tp_broadcast_client_ = std::make_shared<P2PBroadcastClient>(
            config_.scheduler_config.worker_grpc_addrs,
            config_.scheduler_config.p2p_cancel_broadcast_timeout_ms,
            makeConnectFailureReporter(metrics_reporter_));
        if (!tp_broadcast_client_->init()) {
            RTP_LLM_LOG_ERROR("decode connector init failed: tp_broadcast_client init failed");
            return false;
        }
        read_scheduler_ =
            std::make_unique<P2PSchedulerDecodeRead>(config_.scheduler_config, metrics_reporter_, tp_broadcast_client_);
        std::string process_id = autil::NetUtil::getBindIp() + "_pid_" + std::to_string(getpid()) + "_timestamp_"
                                 + std::to_string(currentTimeUs());
        if (!read_scheduler_->init(process_id)) {
            RTP_LLM_LOG_ERROR("decode connector init failed: scheduler init failed");
            return false;
        }
    }

    auto receiver = p2p_internal::createAndRegisterTransferBackend(
        config_.worker_config, layer_block_converter_, transfer::TransferBackendRole::kReceiver, metrics_reporter_).receiver;
    if (!receiver) {
        RTP_LLM_LOG_ERROR("decode connector init failed: transfer backend init failed");
        return false;
    }
    read_worker_ = std::make_unique<P2PWorkerDecodeRead>(
        config_.worker_config, layer_block_converter_, metrics_reporter_, receiver);
    if (!read_worker_->initialized()) {
        RTP_LLM_LOG_ERROR("decode connector init failed: worker init failed");
        return false;
    }
    if (config_.p2p_writeback_enable) {
        auto sender = p2p_internal::createAndRegisterTransferBackend(config_.worker_config,
                                                                     layer_block_converter_,
                                                                     transfer::TransferBackendRole::kSender,
                                                                     metrics_reporter_)
                          .sender;
        write_worker_ = std::make_unique<P2PWorkerDecodeWrite>(
            config_.worker_config, layer_block_converter_, sender, config_.writeback_step_tracker);
        if (!write_worker_->init()) {
            RTP_LLM_LOG_ERROR("decode connector init failed: write worker init failed");
            return false;
        }
        if (config_.writebackWorkerIndex() == 0) {
            write_scheduler_ = std::make_unique<P2PSchedulerDecodeWrite>(
                config_.scheduler_config, tp_broadcast_client_, *write_worker_, metrics_reporter_);
            if (!write_scheduler_->init()) {
                return false;
            }
        }
    }
    return true;
}

std::shared_ptr<AsyncContext> P2PConnectorDecode::read(const KVCacheResourcePtr&    resource,
                                                       const std::shared_ptr<Meta>& meta,
                                                       int                          start_read_block_index,
                                                       int                          read_block_num) {
    if (!meta || !resource || !meta->generateStream()) {
        RTP_LLM_LOG_WARNING("asyncRead failed, meta, resource, or generate_stream is null");
        return nullptr;
    }

    std::pair<int, int> block_range{start_read_block_index, read_block_num};
    const auto routing = meta->p2pRouting();
    const bool no_transfer = read_block_num == 0 || (routing && !routing->decode_needs_compute);
    const auto          make_failed_context = [&](const ErrorInfo& error_info) {
        auto failed_context = std::make_shared<P2PConnectorAsyncReadContext>(
            resource,
            meta->p2pRouting().value_or(Meta::P2PRoutingContext{}).unique_key,
            nullptr,
            config_.scheduler_config.p2p_lease_query_timeout_ms);
        failed_context->markStartFailed(error_info);
        return failed_context;
    };
    if (read_scheduler_ == nullptr) {
        ErrorInfo error_info(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "P2P scheduler is not ready");
        RTP_LLM_LOG_WARNING("asyncRead failed: %s", error_info.ToString().c_str());
        return make_failed_context(error_info);
    }
    auto result = read_scheduler_->asyncRead(resource, meta, block_range, no_transfer);
    if (!result.ok()) {
        RTP_LLM_LOG_WARNING("asyncRead failed, unique_key: %s, error: %s",
                            meta->p2pRouting().value_or(Meta::P2PRoutingContext{}).unique_key.c_str(),
                            result.error_info.ToString().c_str());
        return make_failed_context(result.error_info);
    }
    return result.context;
}

void P2PConnectorDecode::cancelRead(const std::shared_ptr<AsyncContext>& context) {
    if (!read_scheduler_) {
        return;
    }
    read_scheduler_->cancel(std::dynamic_pointer_cast<P2PConnectorAsyncReadContext>(context));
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

void setP2PResponseOk(FunctionResponsePB& response) {
    auto* p2p_response = response.mutable_p2p_response();
    p2p_response->set_error_code(ErrorCodePB::NONE_ERROR);
    p2p_response->set_error_message("");
}

}  // namespace

bool P2PConnectorDecode::readPerRank(int64_t                                 request_id,
                                     const std::string&                      unique_key,
                                     int64_t                                 deadline_ms,
                                     const P2PConnectorBroadcastTpRequestPB& p2p_request,
                                     FunctionResponsePB&                     response) {
    auto reject_read = [&response](const std::string& message) {
        ErrorInfo error_info(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, message);
        setP2PResponse(response, error_info);
        return false;
    };
    if (unique_key.empty()) {
        return reject_read("READ request has empty unique_key");
    }
    if (deadline_ms <= currentTimeMs()) {
        return reject_read("READ request deadline has expired");
    }

    // 「routes 为空」是权威的「本 worker 无任务」信号，取代了 allow_empty_projection。
    if (p2p_request.routes_size() == 0) {
        RTP_LLM_LOG_DEBUG("executeRead: no routes for this worker, request_id=%ld, unique_key=%s",
                          request_id,
                          unique_key.c_str());
        setP2PResponseOk(response);
        return true;
    }

    P2PWorkerRoutePlan worker_plan;
    worker_plan.plan_digest = p2p_request.plan_digest();
    std::set<std::string> route_layer_tag_keys;
    for (const auto& route_pb : p2p_request.routes()) {
        const auto     local = RouteCodec::decode(route_pb);
        P2PWorkerRoute worker_route;
        worker_route.route_id  = local.route_id;
        worker_route.cache_tag = local.cache_tag;
        worker_route.storage_tag = config_.worker_config.topology ?
            ShardLayoutFactory::localTag(*config_.worker_config.topology, local.cache_tag) : local.cache_tag;
        worker_route.partition = local.partition;
        worker_route.slice     = local.slice;
        worker_route.slice_payload_bytes = route_pb.slice_payload_bytes();
        worker_route.linear_qkv_segments = local.linear_qkv_segments;

        for (const auto& layer_block_pb : route_pb.layer_blocks()) {
            auto layer_id           = layer_block_pb.layer_id();
            auto cache_keys         = layer_block_pb.cache_keys();
            auto block_ids          = layer_block_pb.block_ids();
            if (cache_keys.size() != block_ids.size()) {
                const std::string error_message = "cache_keys size " + std::to_string(cache_keys.size())
                                                  + " != block_ids size " + std::to_string(block_ids.size())
                                                  + " for unique_key=" + unique_key
                                                  + ", layer_id=" + std::to_string(layer_id);
                RTP_LLM_LOG_WARNING("executeRead rejected malformed request, request_id=%ld, unique_key=%s, layer_id=%d, "
                                    "cache_keys=%d, block_ids=%d",
                                    request_id,
                                    unique_key.c_str(),
                                    layer_id,
                                    cache_keys.size(),
                                    block_ids.size());
                return reject_read(error_message);
            }
            if (cache_keys.empty() || !config_.worker_config.topology
                || static_cast<size_t>(layer_id) >= config_.worker_config.topology->layers().size()) {
                return reject_read("READ request has empty blocks or invalid layer");
            }
            const auto& layer = config_.worker_config.topology->layer(layer_id);
            if (std::find(layer.group_tags.begin(), layer.group_tags.end(), layer_block_pb.cache_tag())
                == layer.group_tags.end()) {
                return reject_read("READ request cache tag is not owned by layer");
            }
            // A validated layer tag also establishes route topology membership.
            // Reject the mismatch before worker code performs a group lookup.
            if (worker_route.storage_tag != layer_block_pb.cache_tag()) {
                return reject_read("READ route cache tag does not match layer block cache tag");
            }
            // route 内的 (layer, tag) 唯一；跨 route 允许重复（同一层不同 route 写不同字节区间）。
            const std::string layer_tag_key = std::to_string(local.route_id) + "@" + std::to_string(layer_id) + ":"
                                              + layer_block_pb.cache_tag();
            if (!route_layer_tag_keys.insert(layer_tag_key).second) {
                return reject_read("READ request contains duplicate layer/tag within one route");
            }
            const std::set<int64_t> distinct_keys(cache_keys.begin(), cache_keys.end());
            if (distinct_keys.size() != static_cast<size_t>(cache_keys.size())) {
                return reject_read("READ request contains duplicate cache key");
            }
            auto layer_cache_buffer = std::make_shared<LayerCacheBuffer>(layer_id, layer_block_pb.cache_tag());
            for (size_t i = 0; i < cache_keys.size(); i++) {
                layer_cache_buffer->addBlockId(cache_keys[i], block_ids[i]);
            }
            worker_route.layer_buffers.push_back(layer_cache_buffer);
        }
        if (worker_route.layer_buffers.empty()) {
            return reject_read("READ route has no layer blocks");
        }
        worker_plan.routes.push_back(std::move(worker_route));
    }
    int64_t physical_completion_time_us = 0;
    ErrorInfo error_info =
        read_worker_->read(request_id, unique_key, deadline_ms, worker_plan, &physical_completion_time_us);
    if (error_info.hasError()) {
        RTP_LLM_LOG_WARNING("executeRead failed, request_id: %ld, unique_key: %s, error: %s",
                            request_id,
                            unique_key.c_str(),
                            error_info.ToString().c_str());
    }
    setP2PResponse(response, error_info);
    if (error_info.ok() && physical_completion_time_us > 0) {
        response.mutable_p2p_response()->set_kv_complete_time_us(physical_completion_time_us);
    }
    return error_info.ok();
}

bool P2PConnectorDecode::cancelReadPerRank(const std::string& unique_key,
                                           int64_t            request_deadline_ms,
                                           FunctionResponsePB& response) {
    bool ret = read_worker_->cancelRead(unique_key, request_deadline_ms);
    setP2PResponseOk(response);
    return ret;
}

bool P2PConnectorDecode::queryLeaseStatusPerRank(const std::string&        unique_key,
                                                 P2PConnectorBroadcastType operation,
                                                 FunctionResponsePB&       response) {
    response.mutable_p2p_response()->Clear();
    bool sealed       = false;
    int  started_ops  = 0;
    int  finished_ops = 0;
    bool stopped      = false;
    bool found        = false;

    if (operation == READ) {
        found = read_worker_->queryLeaseStatus(unique_key, sealed, started_ops, finished_ops, stopped);
        // Missing leases are deliberately reported stopped; the worker checks the
        // registration fence under the same lock before returning not-found.
    } else if (operation == WRITE) {
        found =
            write_worker_ && write_worker_->queryLeaseStatus(unique_key, sealed, started_ops, finished_ops, stopped);
        if (!found) {
            setP2PResponse(response,
                           ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "unknown write task"));
            return false;
        }
    } else {
        setP2PResponse(response, ErrorInfo(ErrorCode::INVALID_PARAMS, "invalid lease operation"));
        return false;
    }

    setP2PResponseOk(response);
    auto* lease_status = response.mutable_p2p_response()->mutable_lease_status();
    lease_status->set_sealed(sealed);
    lease_status->set_started_ops(started_ops);
    lease_status->set_finished_ops(finished_ops);
    lease_status->set_stopped(stopped);

    RTP_LLM_LOG_DEBUG(
        "executeQueryLeaseStatus: unique_key=%s operation=%d found=%d sealed=%d started=%d finished=%d stopped=%d",
        unique_key.c_str(),
        operation,
        found,
        sealed,
        started_ops,
        finished_ops,
        stopped);
    return true;
}

void P2PConnectorDecode::stopWriteback(int64_t steady_deadline_ms) {
    if (write_scheduler_) {
        write_scheduler_->stop(steady_deadline_ms);
    }
}

ErrorInfo P2PConnectorDecode::selectWriteSource(KVCacheResource&               resource,
                                                int                            input_length,
                                                size_t                         kv_ready_token_count,
                                                const Meta::P2PRoutingContext& routing) {
    return write_scheduler_ ?
               write_scheduler_->selectSourceBlocks(resource, input_length, kv_ready_token_count, routing) :
               ErrorInfo(ErrorCode::INVALID_PARAMS, "decode writeback scheduler unavailable");
}

std::shared_ptr<AsyncContext> P2PConnectorDecode::write(KVCacheResourcePtr      resource,
                                                        std::vector<int>        token_ids,
                                                        int                     input_length,
                                                        size_t                  kv_ready_token_count,
                                                        Meta::P2PRoutingContext routing) {
    return write_scheduler_ ? write_scheduler_->asyncWrite(
               std::move(resource), std::move(token_ids), input_length, kv_ready_token_count, std::move(routing)) :
                              nullptr;
}

void P2PConnectorDecode::cancelWrite(const std::shared_ptr<AsyncContext>& context) {
    if (!write_scheduler_) {
        return;
    }
    write_scheduler_->cancel(std::dynamic_pointer_cast<P2PConnectorAsyncWriteContext>(context));
}

bool P2PConnectorDecode::writePerRank(const P2PConnectorBroadcastTpRequestPB& request, FunctionResponsePB& response) {
    response.mutable_p2p_response()->Clear();
    const auto deadline_ms = p2p_internal::writebackLocalDeadline(request.transfer_timeout_ms());
    const auto reject      = [&](const std::string& message) {
        P2PConnector::setP2PResponse(response,
                                     ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, message));
        if (write_worker_) {
            write_worker_->cancelWrite(request.unique_key(),
                                       currentTimeMs() + config_.worker_config.load_cache_timeout_ms);
        }
        return false;
    };
    if (!write_worker_) {
        return reject("decode writeback disabled");
    }
    if (deadline_ms == 0) {
        return reject("writeback requires a positive remaining transfer budget");
    }
    P2PWorkerRoutePlan plan;
    plan.plan_digest = request.plan_digest();
    for (const auto& pb : request.routes()) {
        const auto     local = RouteCodec::decode(pb);
        P2PWorkerRoute route;
        route.route_id  = local.route_id;
        route.cache_tag = local.cache_tag;
        route.partition = local.partition;
        route.slice     = local.slice;
        route.slice_payload_bytes = pb.slice_payload_bytes();
        if (local.peer_index < 0 || local.peer_index >= request.peer_workers_size()) {
            return reject("write route peer index out of range");
        }
        const auto& peer = request.peer_workers(local.peer_index);
        if (peer.ip().empty() || peer.cache_store_port() <= 0 || peer.cache_store_port() > 65535) {
            return reject("write route has invalid peer endpoint");
        }
        route.dst_ip   = peer.ip();
        route.dst_port = peer.cache_store_port();
        for (const auto& layer : pb.layer_blocks()) {
            if (layer.layer_id() < config_.worker_config.global_layer_begin
                || layer.layer_id() > static_cast<uint32_t>(std::numeric_limits<int>::max())
                || layer.cache_keys().empty() || layer.cache_keys_size() != layer.block_ids_size()) {
                return reject("write route has invalid layer or key/block pairs");
            }
            auto buffer = std::make_shared<LayerCacheBuffer>(
                layer.layer_id() - config_.worker_config.global_layer_begin, layer.cache_tag());
            std::set<int64_t> keys;
            for (int i = 0; i < layer.cache_keys_size(); ++i) {
                if (layer.block_ids(i) == 0
                    || layer.block_ids(i) > static_cast<uint32_t>(std::numeric_limits<int>::max())
                    || !keys.insert(layer.cache_keys(i)).second) {
                    return reject("write request contains invalid block or duplicate key");
                }
                buffer->addBlockId(layer.cache_keys(i), layer.block_ids(i));
            }
            route.layer_buffers.push_back(std::move(buffer));
        }
        plan.routes.push_back(std::move(route));
    }
    const auto error = write_worker_->write(request.unique_key(), deadline_ms, plan, request.writeback_kv_step());
    if (error.hasError()) {
        write_worker_->cancelWrite(request.unique_key(), deadline_ms);
    }
    P2PConnector::setP2PResponse(response, error);
    return error.ok();
}

bool P2PConnectorDecode::cancelWritePerRank(const std::string& unique_key, FunctionResponsePB& response) {
    if (!write_worker_) {
        P2PConnector::setP2PResponse(
            response, ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "decode writeback disabled"));
        return false;
    }
    const bool ret =
        write_worker_->cancelWrite(unique_key, currentTimeMs() + config_.worker_config.load_cache_timeout_ms);
    P2PConnector::setP2PResponse(
        response,
        ret ? ErrorInfo::OkStatus() :
              ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, "could not record write cancellation"));
    return ret;
}

}  // namespace rtp_llm
