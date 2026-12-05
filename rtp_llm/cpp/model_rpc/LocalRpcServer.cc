#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <thread>
#include <c10/core/InferenceMode.h>
#include "autil/EnvUtil.h"
#include "autil/Scope.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/model_rpc/LocalRpcServer.h"
#include "rtp_llm/cpp/model_rpc/PDCancelRegistry.h"
#include "rtp_llm/cpp/model_rpc/PDRequestUtils.h"
#include "rtp_llm/cpp/model_rpc/RpcTimeoutUtils.h"
#include "rtp_llm/cpp/multimodal_processor/MMProcessorConfig.h"
#include "rtp_llm/cpp/model_rpc/BatchStreamOutputCollector.h"
#include "rtp_llm/cpp/model_rpc/QueryConverter.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/config/EplbConfig.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorMetrics.h"
#include "rtp_llm/cpp/telemetry/PhaseSpanSynthesizer.h"

using namespace std;

namespace rtp_llm {

namespace {
constexpr int64_t kRpcOutputWaitTimeoutMs        = 500;
constexpr size_t  kAllocatorDumpReplayHistoryMax = 1024;

std::string batchTraceMetadata(const grpc::ServerContext* context, const char* key, size_t max_size) {
    if (context == nullptr) {
        return {};
    }
    const auto& metadata = context->client_metadata();
    const auto  it       = metadata.find(key);
    if (it == metadata.end() || it->second.size() > max_size) {
        return {};
    }
    return std::string(it->second.data(), it->second.size());
}

class BatchItemTraceCarrier: public opentelemetry::context::propagation::TextMapCarrier {
public:
    explicit BatchItemTraceCarrier(const TraceContextPB& context): context_(context) {}
    opentelemetry::nostd::string_view Get(opentelemetry::nostd::string_view key) const noexcept override {
        if (key == "traceparent" && context_.traceparent().size() <= 256) {
            return context_.traceparent();
        }
        if (key == "tracestate" && context_.tracestate().size() <= 512) {
            return context_.tracestate();
        }
        return "";
    }
    void Set(opentelemetry::nostd::string_view, opentelemetry::nostd::string_view) noexcept override {}

private:
    const TraceContextPB& context_;
};

opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span>
startBatchItemSpan(const GenerateInputPB&                                              input,
                   const opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span>& rpc_span) {
    if (!telemetry::TelemetryRuntime::isActive()) {
        return {};
    }
    try {
        opentelemetry::trace::StartSpanOptions options;
        options.kind = opentelemetry::trace::SpanKind::kInternal;
        if (rpc_span) {
            options.parent = rpc_span->GetContext();
        }
        if (input.request_info().has_trace_context()) {
            BatchItemTraceCarrier carrier(input.request_info().trace_context());
            auto propagator = opentelemetry::context::propagation::GlobalTextMapPropagator::GetGlobalPropagator();
            opentelemetry::context::Context empty_context;
            auto                            parent = propagator->Extract(carrier, empty_context);
            if (opentelemetry::trace::GetSpan(parent)->GetContext().IsValid()) {
                options.parent = parent;
            }
        }
        return telemetry::TelemetryRuntime::tracer()->StartSpan("rtp_llm.batch_generate_request", options);
    } catch (...) {
        return {};
    }
}

void recordBatchItemCompletion(telemetry::GrpcStatusSpanGuard&        guard,
                               const std::shared_ptr<GenerateStream>& stream,
                               const GenerateInput&                   input,
                               bool                                   request_ok,
                               const char*                            error_type) {
    if (!guard.valid()) {
        return;
    }
    const auto             time_info = stream ? stream->getTimeInfo() : GenerateStream::TimeInfo{};
    telemetry::PhaseTiming timing;
    timing.begin_time_us           = stream ? time_info.begin_time_us : input.begin_time_us;
    timing.running_started         = time_info.running_started;
    timing.running_started_time_us = time_info.running_started_time_us;
    timing.first_token_committed   = time_info.first_token_committed;
    timing.first_token_time_us     = time_info.first_token_time_us;
    timing.generation_done         = time_info.generation_done;
    timing.generation_done_time_us = time_info.generation_done_time_us;
    timing.synthesis_end_time_us   = currentTimeUs();
    timing.request_id              = stream ? stream->streamId() : input.request_id;
    timing.error_type              = error_type;
    if (stream && request_ok && time_info.generation_done) {
        const auto sequence_count =
            stream->hasNumBeams() ? std::max(stream->numReturnSequences(), 1) : stream->currentBatchSize();
        telemetry::setUsageTokenAttributes(
            guard, (int64_t)stream->inputLength(), (int64_t)(stream->outputTokenLen() * sequence_count));
    }
    telemetry::synthesizePhaseSpans(guard.sharedSpan(), timing, telemetry::PhaseRole::Fusion, request_ok);
}

std::string endpointHost(std::string endpoint) {
    const auto scheme_separator = endpoint.find(':');
    if (endpoint.compare(0, scheme_separator, "ipv4") == 0 || endpoint.compare(0, scheme_separator, "ipv6") == 0) {
        endpoint.erase(0, scheme_separator + 1);
    }
    if (!endpoint.empty() && endpoint.front() == '[') {
        const auto closing_bracket = endpoint.find(']');
        return closing_bracket == std::string::npos ? std::string() : endpoint.substr(1, closing_bracket - 1);
    }
    const auto port_separator = endpoint.rfind(':');
    return port_separator == std::string::npos ? endpoint : endpoint.substr(0, port_separator);
}

bool constantTimeEquals(const std::string& lhs, const std::string& rhs) {
    size_t       difference = lhs.size() ^ rhs.size();
    const size_t length     = std::max(lhs.size(), rhs.size());
    for (size_t index = 0; index < length; ++index) {
        const unsigned char left  = index < lhs.size() ? static_cast<unsigned char>(lhs[index]) : 0;
        const unsigned char right = index < rhs.size() ? static_cast<unsigned char>(rhs[index]) : 0;
        difference |= left ^ right;
    }
    return difference == 0;
}

bool validAllocatorDumpId(const std::string& dump_id) {
    if (dump_id.empty() || dump_id.size() > 64) {
        return false;
    }
    return std::all_of(dump_id.begin(), dump_id.end(), [](unsigned char character) {
        return (character >= '0' && character <= '9') || (character >= 'A' && character <= 'Z')
               || (character >= 'a' && character <= 'z') || character == '-';
    });
}

std::string formatRequestLogTag(const std::string& request_key, const RequestInfo& request_info) {
    std::string tag = "request [" + request_key + "]";
    if (!request_info.trace_id.empty()) {
        tag += ", trace id [" + request_info.trace_id + "]";
    }
    if (!request_info.request_id.empty()) {
        tag += ", source request id [" + request_info.request_id + "]";
    }
    if (!request_info.frontend_ip.empty()) {
        tag += ", frontend ip [" + request_info.frontend_ip + "]";
    }
    if (!request_info.dash_ip.empty()) {
        tag += ", dash ip [" + request_info.dash_ip + "]";
    }
    if (!request_info.source_role.empty()) {
        tag += ", source role [" + request_info.source_role + "]";
    }
    return tag;
}

class BatchStreamCleanupGuard {
public:
    explicit BatchStreamCleanupGuard(std::vector<GenerateStreamPtr>& streams): streams_(streams) {}

    ~BatchStreamCleanupGuard() {
        if (dismissed_ || streams_.empty()) {
            return;
        }

        size_t cancelled_streams = 0;
        for (size_t i = handled_stream_count_; i < streams_.size(); ++i) {
            const auto& stream = streams_[i];
            if (!stream) {
                continue;
            }
            try {
                if (stream->getStatus() == StreamState::FINISHED || stream->hasError()
                    || stream->hasEvent(StreamEvents::GenerateDone)
                    || stream->hasEvent(StreamEvents::PrefillHandoffReady)) {
                    continue;
                }
                stream->reportError(ErrorCode::CANCELLED, "batch generate call exited before all streams finished");
                ++cancelled_streams;
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("failed to cancel batch stream [%ld]: %s", stream->streamId(), e.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR("failed to cancel batch stream [%ld]: unknown exception", stream->streamId());
            }
        }
        RTP_LLM_LOG_WARNING("BatchGenerateCall cleanup completed, cancelled_streams=%zu", cancelled_streams);
    }

    void markHandled(size_t stream_index) noexcept {
        if (handled_stream_count_ <= stream_index) {
            handled_stream_count_ = stream_index + 1;
        }
    }

    void dismiss() noexcept {
        dismissed_ = true;
    }

private:
    std::vector<GenerateStreamPtr>& streams_;
    size_t                          handled_stream_count_{0};
    bool                            dismissed_{false};
};

}  // namespace

grpc::Status LocalRpcServer::init(const EngineInitParams&                       maga_init_params,
                                  std::unique_ptr<ProposeModelEngineInitParams> propose_params,
                                  py::object                                    mm_process_engine) {
    meta_.reset(new RpcServerRuntimeMeta());
    maga_init_params_                      = maga_init_params;
    weight_manager_                        = maga_init_params.weight_manager;
    metrics_reporter_                      = maga_init_params.metrics_reporter;
    torch_allocator_dump_enabled_          = false;
    torch_allocator_dump_auth_token_       = "";
    torch_allocator_dump_cooldown_seconds_ = 60.0;
    {
        std::lock_guard<std::mutex> lock(torch_allocator_dump_mutex_);
        torch_allocator_dump_in_progress_              = false;
        torch_allocator_dump_has_completed_            = false;
        torch_allocator_dump_active_started_by_public_ = false;
        torch_allocator_dump_active_internal_started_  = false;
        torch_allocator_dump_active_id_.clear();
        torch_allocator_dump_ids_.clear();
        torch_allocator_dump_id_order_.clear();
    }
    if (!maga_init_params_.server_config.is_none()) {
        const auto& server_config = maga_init_params_.server_config;
        if (py::hasattr(server_config, "enable_torch_allocator_dump")) {
            torch_allocator_dump_enabled_ = server_config.attr("enable_torch_allocator_dump").cast<bool>();
        }
        if (py::hasattr(server_config, "torch_allocator_dump_auth_token")) {
            torch_allocator_dump_auth_token_ =
                server_config.attr("torch_allocator_dump_auth_token").cast<std::string>();
        }
        if (py::hasattr(server_config, "torch_allocator_dump_cooldown_seconds")) {
            torch_allocator_dump_cooldown_seconds_ =
                server_config.attr("torch_allocator_dump_cooldown_seconds").cast<double>();
        }
    }
    if (!std::isfinite(torch_allocator_dump_cooldown_seconds_) || torch_allocator_dump_cooldown_seconds_ < 0) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "allocator dump cooldown must be finite and non-negative");
    }
    if (torch_allocator_dump_enabled_ && torch_allocator_dump_auth_token_.empty()) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "allocator dump authentication token is required when enabled");
    }
    if (maga_init_params_.kv_cache_config.enable_synthetic_kv_cache
        && maga_init_params_.kv_cache_config.synthetic_kv_cache_auth_token.empty()) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "synthetic KV cache authentication token is required when enabled");
    }
    RTP_LLM_LOG_INFO("LocalRpcServer aux_string %s", maga_init_params_.misc_config.aux_string.c_str());
    propose_maga_init_params_ = propose_params.get();

    const auto mm_decision = resolveAndLogMMProcessorKind(maga_init_params.model_config_.mm_model_config.is_multimodal,
                                                          maga_init_params.vit_config.vit_separation,
                                                          !mm_process_engine.is_none(),
                                                          maga_init_params.pd_sep_config.role_type,
                                                          maga_init_params.parallelism_config.tp_rank,
                                                          maga_init_params.parallelism_config.pp_rank,
                                                          maga_init_params.model_config_.model_type,
                                                          "LocalRpcServer");
    const auto mm_kind     = mm_decision.kind;
    if (!mm_decision.ok()) {
        RTP_LLM_LOG_ERROR("%s", mm_decision.error.c_str());
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, mm_decision.error);
    }

    {
        pybind11::gil_scoped_release release;
        RTP_LLM_CHECK_WITH_INFO(!PyGILState_Check(),
                                "running engine init with gil held may cause program hang, please check");
        engine_.reset(new NormalEngine(maga_init_params, std::move(propose_params)));
    }
    if (mm_kind == MMProcessorKind::LOCAL) {
        mm_processor_.reset(new LocalMultimodalProcessor(mm_process_engine,
                                                         maga_init_params.model_config_.mm_model_config,
                                                         maga_init_params.model_config_.max_seq_len));
    } else if (mm_kind == MMProcessorKind::REMOTE) {
        mm_processor_.reset(new RemoteMultimodalProcessor(maga_init_params.model_config_.mm_model_config,
                                                          maga_init_params.model_config_.max_seq_len,
                                                          maga_init_params.vit_config.output_transport,
                                                          metrics_reporter_,
                                                          maga_init_params.parallelism_config.local_rank));
    }

    return grpc::Status::OK;
}

void LocalRpcServer::updateRuntimeEndpoints(const RuntimeConfig& runtime_config) {
    if (services_started_) {
        RTP_LLM_FAIL("runtime endpoints can only be updated before services start");
    }
    engine_->resourceContext().cache_manager->updateRuntimeEndpoints(runtime_config,
                                                                     autil::EnvUtil::getEnv("RequestedIP", ""));
    maga_init_params_.runtime_config.worker_addrs      = runtime_config.worker_addrs;
    maga_init_params_.runtime_config.worker_grpc_addrs = runtime_config.worker_grpc_addrs;
}

void LocalRpcServer::startServices() {
    if (services_started_) {
        return;
    }
    // Open the multimodal RDMA reader before starting the engine loop.
    if (mm_processor_) {
        mm_processor_->startTransport();
    }
    RTP_LLM_CHECK_WITH_INFO(engine_ != nullptr, "RPC engine is missing");
    THROW_IF_STATUS_ERROR(engine_->startLoop());
    if (maga_init_params_.parallelism_config.tp_rank == 0
        && !maga_init_params_.runtime_config.worker_grpc_addrs.empty()) {
        tp_broadcaster_ = std::make_shared<BroadcastManager>(maga_init_params_.runtime_config.worker_grpc_addrs);
        if (!tp_broadcaster_->init()) {
            RTP_LLM_LOG_WARNING("failed to init TP broadcaster");
            tp_broadcaster_.reset();
        }
    }
    services_started_ = true;
}

grpc::Status LocalRpcServer::serializeErrorMsg(const string& request_key, ErrorInfo error_info) {
    return serializeErrorMsg(request_key, RequestInfo(), error_info);
}

grpc::Status
LocalRpcServer::serializeErrorMsg(const string& request_key, const RequestInfo& request_info, ErrorInfo error_info) {
    const auto error_msg   = error_info.ToString();
    auto       log_message = error_msg;
    const auto role        = maga_init_params_.pd_sep_config.role_type;
    if (role == RoleType::PREFILL || role == RoleType::DECODE) {
        log_message = "reporter_role=" + roleTypeToString(role) + " stage=rpc_response request_key=" + request_key
                      + " tp_rank=" + std::to_string(maga_init_params_.parallelism_config.tp_rank)
                      + (request_info.request_id.empty() ? "" : " source_request_id=" + request_info.request_id)
                      + (request_info.trace_id.empty() ? "" : " trace_id=" + request_info.trace_id) + ": " + error_msg;
    }
    const auto request_log_tag = formatRequestLogTag(request_key, request_info);
    RTP_LLM_LOG_WARNING("%s, error_code=%d error_name=%s error_message=[%s]",
                        request_log_tag.c_str(),
                        static_cast<int>(error_info.code()),
                        ErrorCodeToString(error_info.code()).c_str(),
                        log_message.c_str());
    auto           grpc_error_code = transErrorCodeToGrpc(error_info.code());
    ErrorDetailsPB error_details;
    error_details.set_error_code(static_cast<int>(error_info.code()));
    error_details.set_error_message(error_msg);
    std::string error_details_serialized;
    if (error_details.SerializeToString(&error_details_serialized)) {
        return grpc::Status(grpc_error_code, error_msg, error_details_serialized);
    } else {
        RTP_LLM_LOG_WARNING("%s error details serialize to string failed", request_log_tag.c_str());
        return grpc::Status(grpc_error_code, error_msg);
    }
}

grpc::Status LocalRpcServer::pollStreamOutput(grpc::ServerContext*                         context,
                                              const string&                                request_key,
                                              WriterInterface*                             writer,
                                              std::shared_ptr<GenerateStream>&             stream,
                                              const std::function<FirstError::Snapshot()>& check_remote) {
    RTP_LLM_PROFILE_FUNCTION();
    // Observe local and remote failures before waiting for another token.
    // Decode replays the Prefill token into its queue even for non-streaming
    // requests. Collect these internal blocks into one RPC output while retaining
    // optional first-token tensors; streaming and other roles keep block semantics.
    const bool  pd_decode             = stream->queryPdSep() && stream->resourceContext().role_type == RoleType::DECODE;
    const bool  collect_pd_output     = pd_decode && !stream->isStreaming();
    const bool  measure_token_output  = pd_decode && stream->isStreaming() && metrics_reporter_;
    int64_t     first_token_write_us  = 0;
    bool        second_token_reported = false;
    const auto& config                = *stream->generateConfig();
    BatchStreamOutputCollector complete_output(config.aux_info ? config.logits_index : std::nullopt);
    while (true) {
        auto remote_error = check_remote ? check_remote() : FirstError::Snapshot{};
        auto first        = FirstError::earlier(stream->firstError(), remote_error);
        if (first.error.hasError()) {
            stream->reportError(first.error.code(), first.error.ToString());
            return serializeErrorMsg(request_key, stream->generateInput()->request_info, first.error);
        }
        const auto result = stream->nextOutputForRpc(kRpcOutputWaitTimeoutMs);
        if (isCancelled(context)) {
            stream->reportError(ErrorCode::CANCELLED, "request cancelled by user");
            RTP_LLM_LOG_WARNING("request [%s] cancelled by user", request_key.c_str());
            return grpc::Status(grpc::StatusCode::CANCELLED, "request cancelled by user");
        }
        if (!result.ok()) {
            if (result.status().code() == ErrorCode::OUTPUT_QUEUE_NO_UPDATE) {
                continue;
            }
            if (result.status().code() == ErrorCode::FINISHED) {
                if (collect_pd_output) {
                    return serializeErrorMsg(request_key,
                                             stream->generateInput()->request_info,
                                             ErrorInfo(ErrorCode::UNKNOWN_ERROR,
                                                       "non-streaming PD request finished without terminal output"));
                }
                break;
            }
            return serializeErrorMsg(request_key, stream->generateInput()->request_info, result.status());
        }
        auto       output          = result.value();
        const bool terminal_output = !output.generate_outputs.empty()
                                     && std::all_of(output.generate_outputs.begin(),
                                                    output.generate_outputs.end(),
                                                    [](const auto& item) { return item.finished; });
        if (collect_pd_output && !output.frontend_metric_only) {
            const auto status = complete_output.add(std::move(output));
            if (!status.ok()) {
                stream->reportError(status.code(), status.ToString());
                return serializeErrorMsg(request_key, stream->generateInput()->request_info, status);
            }
            if (!terminal_output) {
                continue;
            }
            output = complete_output.finish();
        }
        RTP_LLM_LOG_DEBUG("request [%s] generate next output success", request_key.c_str());
        GenerateOutputsPB outputs_pb;

        QueryConverter::transResponse(&outputs_pb,
                                      &output,
                                      stream->generateConfig()->aux_info,
                                      maga_init_params_.misc_config.aux_string,
                                      stream->specialTokens().eos_token_id);
        updateAuxInfo(outputs_pb, stream);
        // Packaging runs without the stream lock and can overlap cancellation.
        // Recheck before handing a completed terminal response to the transport.
        if (isCancelled(context)) {
            stream->reportError(ErrorCode::CANCELLED, "request cancelled by user");
            return grpc::Status(grpc::StatusCode::CANCELLED, "request cancelled by user");
        }
        int64_t output_len = 0;
        if (measure_token_output && !second_token_reported && !output.frontend_metric_only) {
            for (const auto& item : output.generate_outputs) {
                if (item.output_ids.defined() && item.output_ids.numel() > 0) {
                    output_len = std::max<int64_t>(output_len, item.aux_info.output_len);
                }
            }
        }
        // Measure the start of the write carrying the token, and only report accepted writes.
        const auto write_time_us = output_len > 0 ? currentTimeUs() : 0;
        if (!writer->Write(outputs_pb)) {
            stream->reportError(ErrorCode::CANCELLED, "write outputs pb failed");
            RTP_LLM_LOG_WARNING("request [%s] write outputs pb failed", request_key.c_str());
            // WriterInterface uses false to signal that its downstream consumer has closed or cancelled.
            return grpc::Status(grpc::StatusCode::CANCELLED, "request output consumer closed");
        }
        if (write_time_us > 0) {
            if (first_token_write_us == 0) {
                first_token_write_us = write_time_us;
            }
            if (output_len >= 2) {
                second_token_reported = true;
                P2PConnectorMetricsCollector collector;
                collector.decode_first_to_second_token_output_us = write_time_us - first_token_write_us;
                const auto handoff_ready_us                      = stream->p2pHandoffReadyTimeUs();
                if (handoff_ready_us > 0) {
                    collector.decode_handoff_ready_to_second_token_output_us = write_time_us - handoff_ready_us;
                }
                metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, &collector);
            }
        }
        if (!output.frontend_metric_only && stream->hasEvent(StreamEvents::PrefillHandoffReady)) {
            if (stream->queryPdSep() && stream->resourceContext().role_type == RoleType::PREFILL) {
                while (!isCancelled(context) && stream->getStatus() != StreamState::FINISHED) {
                    if (stream->checkTimeoutAndHasError()) {
                        return serializeErrorMsg(request_key, stream->statusInfo());
                    }
                    if (stream->deadlineMs() <= currentTimeMs()) {
                        stream->reportError(ErrorCode::GENERATE_TIMEOUT,
                                            "Prefill handoff completion deadline exceeded");
                        return serializeErrorMsg(request_key, stream->statusInfo());
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (isCancelled(context)) {
                    stream->reportError(ErrorCode::CANCELLED, "request cancelled by user");
                    RTP_LLM_LOG_WARNING("request [%s] cancelled by user during Prefill completion wait",
                                        request_key.c_str());
                    return serializeErrorMsg(request_key, stream->statusInfo());
                }
            }
            break;
        }
        if ((collect_pd_output && !output.frontend_metric_only) || (check_remote && terminal_output)) {
            // StartLoad already delivered the handoff. The companion Prefill
            // RPC may still be draining its own output and cleanup.
            break;
        }
    }
    RTP_LLM_LOG_DEBUG("request [%s] local generate done", request_key.c_str());

    return grpc::Status::OK;
}

grpc::Status LocalRpcServer::pollBatchStreamOutput(grpc::ServerContext*                                  context,
                                                   const std::vector<GenerateStreamPtr>&                 streams,
                                                   BatchGenerateOutputsPB*                               response,
                                                   const std::function<void(int64_t, const ErrorInfo&)>& fail_item) {
    std::vector<BatchStreamOutputCollector> collectors;
    collectors.reserve(streams.size());
    for (const auto& stream : streams) {
        collectors.emplace_back(stream && stream->generateConfig()->aux_info ? stream->generateConfig()->logits_index :
                                                                               std::nullopt);
    }
    std::vector<bool> settled(streams.size(), false);
    while (true) {
        if (context && context->IsCancelled()) {
            return grpcStatusFromErrorInfo({ErrorCode::CANCELLED, "BatchGenerateCall cancelled"});
        }
        bool all_finished = true;
        bool progress     = false;
        for (size_t i = 0; i < streams.size(); ++i) {
            auto stream = streams[i];
            if (!stream || settled[i])
                continue;

            const auto fail = [&](const ErrorInfo& error) {
                fail_item(stream->generateInput()->request_id, error);
                settled[i] = true;
            };
            if (stream->hasError()) {
                fail(stream->statusInfo());
                continue;
            }

            bool terminal_output = false;
            if (stream->hasOutput()) {
                auto output = stream->nextOutput();
                if (!output.ok() && output.status().code() != ErrorCode::FINISHED) {
                    fail(output.status());
                    continue;
                }
                if (output.ok()) {
                    const auto& rows = output.value().generate_outputs;
                    terminal_output  = !rows.empty() && std::all_of(rows.begin(), rows.end(), [](const auto& row) {
                        return row.finished;
                    });
                    auto status      = collectors[i].add(std::move(output.value()));
                    if (!status.ok()) {
                        fail(status);
                        continue;
                    }
                    progress = true;
                }
            }
            if (terminal_output
                || (stream->isFinished() && !stream->hasOutput() && !stream->hasPendingFrontendMetrics())) {
                if (!terminal_output) {
                    fail({ErrorCode::EXECUTION_EXCEPTION, "batch item completed without terminal output"});
                    continue;
                }
                auto  output = collectors[i].finish();
                auto* pb     = response->mutable_results(static_cast<int>(i))->mutable_final_output();
                QueryConverter::transResponse(pb,
                                              &output,
                                              stream->generateConfig()->aux_info,
                                              maga_init_params_.misc_config.aux_string,
                                              stream->specialTokens().eos_token_id);
                updateAuxInfo(*pb, stream);
                settled[i] = true;
            } else if (stream->deadlineMs() <= currentTimeMs()) {
                fail({ErrorCode::GENERATE_TIMEOUT, "batch item deadline exceeded"});
            } else {
                all_finished = false;
            }
        }
        if (all_finished)
            return grpc::Status::OK;
        if (!progress)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

ErrorInfo LocalRpcServer::prepareInput(const GenerateInputPB&                                              input_pb,
                                       std::shared_ptr<GenerateInput>&                                     output,
                                       const opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span>& parent_span,
                                       grpc::ServerContext* server_context) {
    output.reset();
    try {
        output                 = QueryConverter::transQuery(&input_pb);
        const auto& model_type = maga_init_params_.model_config_.model_type;
        if ((model_type == "qwen4_exp" || model_type == "qwen4_exp_mtp") && output->v41_inputs) {
            return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR,
                             "Qwen3.8-Flash-Next requires ordinary image/video media inputs");
        }
        if (mm_processor_ != nullptr && (output->multimodal_inputs || output->v41_inputs)) {
            RTP_LLM_PROFILE_SCOPE("rpc.mm_update_features");
            auto mm_res = updateMultimodalFeaturesWithTrace(*mm_processor_, output, parent_span, server_context);
            if (!mm_res.ok()) {
                return mm_res;
            }
        }
    } catch (const std::invalid_argument& e) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, e.what());
    } catch (const std::exception& e) {
        return ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, e.what());
    } catch (...) {
        return ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "input preparation failed with an unknown exception");
    }
    return ErrorInfo::OkStatus();
}

ErrorInfo LocalRpcServer::collectStreamOutput(grpc::ServerContext*                  context,
                                              std::shared_ptr<GenerateStream>&      stream,
                                              const std::shared_ptr<GenerateInput>& input,
                                              GenerateOutputs&                      last_outputs) {
    std::vector<std::pair<uint64_t, double>> frontend_sp_tpot_samples;
    while (true) {
        const auto output_result = stream->nextOutputForRpc(kRpcOutputWaitTimeoutMs);
        if (isCancelled(context)) {
            const ErrorInfo cancellation(ErrorCode::CANCELLED, "request cancelled by client");
            stream->reportError(cancellation.code(), cancellation.ToString());
            return cancellation;
        }
        if (!output_result.ok()) {
            if (output_result.status().code() == ErrorCode::OUTPUT_QUEUE_NO_UPDATE) {
                continue;
            }
            if (output_result.status().code() != ErrorCode::FINISHED) {
                return output_result.status();
            }
            break;
        }
        const auto& output = output_result.value();
        frontend_sp_tpot_samples.insert(frontend_sp_tpot_samples.end(),
                                        output.frontend_sp_tpot_samples.begin(),
                                        output.frontend_sp_tpot_samples.end());
        if (!output.frontend_metric_only) {
            last_outputs = output;
        }
    }
    last_outputs.frontend_sp_tpot_samples = std::move(frontend_sp_tpot_samples);
    return ErrorInfo::OkStatus();
}

grpc::Status LocalRpcServer::GenerateStreamCall(grpc::ServerContext*                   context,
                                                const GenerateInputPB*                 request,
                                                grpc::ServerWriter<GenerateOutputsPB>* writer) {
    return generateLocalStream(context, request, writer, nullptr);
}

grpc::Status LocalRpcServer::generateLocalStream(grpc::ServerContext*   context,
                                                 const GenerateInputPB* request,
                                                 WriterInterface*       writer,
                                                 PDCancelRegistry*      cancel_registry) try {
    RTP_LLM_PROFILE_SCOPE("rpc.generate_stream_call");
    c10::InferenceMode inference_guard(true);
    AtomicGuard        request_guard(onflight_requests_);
    if (request == nullptr) {
        return serializeErrorMsg("unknown", ErrorInfo(ErrorCode::INVALID_PARAMS, "generate request must not be null"));
    }
    auto request_id = request->request_id();
    RTP_LLM_LOG_DEBUG("receive request %ld", request_id);
    PDCancelRegistry::Handle                   cancel_handle;
    std::optional<PDCancelRegistry::CallGuard> cancel_guard;
    auto                                       generate_context =
        GenerateContext(request_id, request->generate_config().timeout_ms(), context, metrics_reporter_, meta_);
    generate_context.onflight_requests    = &onflight_requests_;
    const int         uncaught_exceptions = std::uncaught_exceptions();
    autil::ScopeGuard rpc_completion_guard([&generate_context, uncaught_exceptions] {
        if (std::uncaught_exceptions() == uncaught_exceptions) {
            generate_context.markRpcHandlingCompleted();
        }
    });
    // gRPC SERVER span doubles as the request span on the fusion path; guard
    // destruction covers CHECK_ERROR_STATUS early returns.
    if (telemetry::TelemetryRuntime::isActive()) {
        auto span = telemetry::startRpcServerSpan(
            "rtp_llm.generate_stream_call", context, false, "RpcService/GenerateStreamCall");
        generate_context.trace_span_guard =
            std::make_unique<telemetry::GrpcStatusSpanGuard>(span, &generate_context.error_status);
        // `request_id` is the Bailian Unitrace index key (string, verified);
        generate_context.trace_span_guard->setAttribute(telemetry::kAttrRequestId, std::to_string(request_id));
    }
    telemetry::PhaseSpanSynthesisScope phase_span_scope([&generate_context](bool exception_unwinding) {
        generate_context.synthesizeTracePhases(telemetry::PhaseRole::Fusion, exception_unwinding);
    });
    if (cancel_registry) {
        const auto timeout_ms = normalizeRpcTimeoutMs(request->generate_config().timeout_ms(),
                                                      maga_init_params_.pd_sep_config.max_rpc_timeout_ms);
        // A fallback has no P2P handoff key. Admission still fences a Cancel that arrived first.
        const auto admission = cancel_registry->admit(*request, "", "", currentTimeMs() + timeout_ms, cancel_handle);
        if (!admission.ok()) {
            generate_context.recordRpcFailure(admission);
            return generate_context.error_status;
        }
        cancel_guard.emplace(*cancel_registry, cancel_handle);
    }
    std::shared_ptr<GenerateInput> input;
    {
        auto mm_res = prepareInput(*request,
                                   input,
                                   generate_context.trace_span_guard ?
                                       generate_context.trace_span_guard->sharedSpan() :
                                       opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span>{},
                                   context);
        if (!mm_res.ok()) {
            generate_context.error_info = mm_res;
            generate_context.error_status =
                serializeErrorMsg(generate_context.request_key, generate_context.request_info, mm_res);
        }
    }
    if (input) {
        generate_context.request_info = input->request_info;
    }
    if (cancel_handle && cancel_handle->canceled.load()) {
        generate_context.recordRpcFailure(cancel_handle->cancel_reason);
    }
    CHECK_ERROR_STATUS(generate_context);
    if (writer == nullptr) {
        generate_context.error_info = ErrorInfo(ErrorCode::INVALID_PARAMS, "generate response writer must not be null");
        generate_context.error_status =
            serializeErrorMsg(generate_context.request_key, generate_context.request_info, generate_context.error_info);
        return generate_context.error_status;
    }
    if (!engine_) {
        throw std::runtime_error("LocalRpcServer engine is not initialized");
    }

    RTP_LLM_LOG_DEBUG("request [%ld] trans to stream success", request_id);
    {
        RTP_LLM_PROFILE_SCOPE("rpc.enqueue_engine");
        if (cancel_handle) {
            auto stream = engine_->makeStream(input);
            generate_context.setStream(stream);
            cancel_registry->attach(cancel_handle, stream);
            if (stream->hasError()) {
                stream->finishWithoutGenerate();
            } else {
                engine_->enqueue(stream);
            }
        } else {
            generate_context.setStream(engine_->enqueue(input));
        }
    }
    if (generate_context.getStream()->hasError()) {
        generate_context.error_status =
            serializeErrorMsg(generate_context.request_key, generate_context.getStream()->statusInfo());
    }
    CHECK_ERROR_STATUS(generate_context);

    RTP_LLM_LOG_DEBUG("request [%ld] enqueue success", request_id);

    generate_context.error_status =
        pollStreamOutput(context, generate_context.request_key, writer, generate_context.getStream());
    if (generate_context.hasError() && generate_context.getStream() && generate_context.getStream()->hasError()) {
        generate_context.error_info = generate_context.getStream()->statusInfo();
    }
    meta_->dequeue(generate_context.request_id, generate_context.getStream());
    return generate_context.error_status;
} catch (const std::exception& e) {
    const auto request_key = request ? std::to_string(request->request_id()) : "unknown";
    return serializeErrorMsg(request_key,
                             ErrorInfo(ErrorCode::EXECUTION_EXCEPTION,
                                       "GenerateStreamCall failed with exception: " + std::string(e.what())));
} catch (...) {
    const auto request_key = request ? std::to_string(request->request_id()) : "unknown";
    return serializeErrorMsg(
        request_key, ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "GenerateStreamCall failed with unknown exception"));
}

grpc::Status LocalRpcServer::BatchGenerateCall(grpc::ServerContext*        context,
                                               const BatchGenerateInputPB* request,
                                               BatchGenerateOutputsPB*     response) {
    return generateLocalBatch(context, request, response, nullptr);
}

grpc::Status LocalRpcServer::generateLocalBatch(grpc::ServerContext*        context,
                                                const BatchGenerateInputPB* request,
                                                BatchGenerateOutputsPB*     response,
                                                PDCancelRegistry*           cancel_registry) {
    grpc::Status rpc_status = grpc::Status::OK;
    auto         rpc_span =
        telemetry::startRpcServerSpan("rtp_llm.batch_generate_call", context, false, "RpcService/BatchGenerateCall");
    telemetry::GrpcStatusSpanGuard rpc_guard(rpc_span, &rpc_status);
    const int                      trace_batch_size = request ? request->inputs_size() : 0;
    rpc_guard.setAttribute("rtp_llm.batch.size", (int64_t)trace_batch_size);
    std::string external_request_id;
    if (rpc_guard.valid()) {
        try {
            const auto batch_id = batchTraceMetadata(context, "x-rtp-llm-batch-request-id", 38);
            if (batch_id.size() == 38 && batch_id.compare(0, 6, "batch-") == 0
                && std::all_of(batch_id.begin() + 6, batch_id.end(), [](char c) {
                       return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
                   })) {
                rpc_guard.setAttribute(telemetry::kAttrRequestId, batch_id);
            }
            external_request_id = batchTraceMetadata(context, "x-rtp-llm-external-request-id", 128);
            if (!external_request_id.empty()) {
                rpc_guard.setAttribute(telemetry::kAttrExternalRequestId, external_request_id);
            }
        } catch (...) {
            // Observation metadata must never change the batch result.
        }
    }
    std::vector<grpc::Status>                                    item_statuses;
    std::vector<std::unique_ptr<telemetry::GrpcStatusSpanGuard>> item_guards;
    if (telemetry::TelemetryRuntime::isActive()) {
        try {
            item_statuses.resize(trace_batch_size);
            item_guards.reserve(trace_batch_size);
            for (int i = 0; i < trace_batch_size; ++i) {
                const auto request_id = std::to_string(request->inputs(i).request_id());
                auto       guard =
                    std::make_unique<telemetry::GrpcStatusSpanGuard>(startBatchItemSpan(request->inputs(i), rpc_span),
                                                                     &item_statuses[i],
                                                                     telemetry::SpanStatusSemantics::Logical);
                guard->setAttribute(telemetry::kAttrRequestId, request_id);
                if (!external_request_id.empty()) {
                    guard->setAttribute(telemetry::kAttrExternalRequestId, external_request_id);
                }
                guard->setAttribute("rtp_llm.batch.index", (int64_t)i);
                guard->setAttribute("gen_ai.span.kind", "LLM");
                guard->setAttribute(telemetry::kAttrRtpLlmPdSep, false);
                item_guards.push_back(std::move(guard));
            }
        } catch (...) {
            // Keep any existing guards alive for business-status settlement.
        }
    }
    telemetry::GrpcStatusSpanGuard empty_item_guard({}, nullptr, telemetry::SpanStatusSemantics::Logical);
    auto                           item_guard = [&](int index) -> telemetry::GrpcStatusSpanGuard& {
        return static_cast<size_t>(index) < item_guards.size() ? *item_guards[index] : empty_item_guard;
    };
    auto mark_item_error = [&](int index, ErrorCode code, const char* description, const char* error_type) {
        auto& guard = item_guard(index);
        if (!guard.valid()) {
            return;
        }
        try {
            item_statuses[index] = grpc::Status(
                code == ErrorCode::CANCELLED ? grpc::StatusCode::CANCELLED : grpc::StatusCode::INTERNAL, description);
            guard.setLogicalErrorType(error_type);
            guard.setAttribute(telemetry::kAttrRtpLlmErrorCode, (int64_t)code);
        } catch (...) {
            // Observation must not replace a business error with a transport error.
        }
    };
    std::vector<GenerateStreamPtr>        streams;
    std::vector<PDCancelRegistry::Handle> cancel_handles;
    // Destroy after the stream cleanup guard, including exception/early-return paths.
    autil::ScopeGuard       cancel_completion([&] {
        if (!cancel_registry)
            return;
        for (size_t i = 0; i < cancel_handles.size(); ++i) {
            if (!cancel_handles[i])
                continue;
            if (i < streams.size() && streams[i])
                meta_->dequeue(cancel_handles[i]->identity.request_id, streams[i]);
            cancel_registry->finishLocal(cancel_handles[i]);
        }
    });
    BatchStreamCleanupGuard stream_cleanup_guard(streams);

    try {
        RTP_LLM_PROFILE_SCOPE("rpc.batch_generate_call");
        c10::InferenceMode inference_guard(true);
        AtomicGuard        request_guard(onflight_requests_);
        if (request == nullptr || response == nullptr) {
            return rpc_status = serializeErrorMsg(
                       "unknown",
                       ErrorInfo(ErrorCode::INVALID_PARAMS, "batch generate request and response must not be null"));
        }
        const int batch_size = request->inputs_size();
        RTP_LLM_LOG_INFO("receive batch generate request, batch_size=%d", batch_size);
        if (batch_size == 0) {
            return grpc::Status::OK;
        }
        response->clear_results();

        std::vector<std::shared_ptr<GenerateInput>> inputs;
        inputs.reserve(batch_size);
        for (int i = 0; i < batch_size; i++) {
            std::shared_ptr<GenerateInput> input;
            auto err = prepareInput(request->inputs(i), input, item_guard(i).sharedSpan(), context);
            if (!err.ok()) {
                // Fill error results for all requests (0..batch_size-1) to maintain 1:1 mapping.
                const bool invalid_params = err.code() == ErrorCode::INVALID_PARAMS;
                for (int j = 0; j < batch_size; j++) {
                    mark_item_error(
                        j, err.code(), "Batch input preparation failed", j == i ? "BusinessError" : "BatchAborted");
                    auto* result = response->add_results();
                    auto* err_pb = result->mutable_error_info();
                    // Internal ErrorCode values and RPC enum values are independent wire contracts.
                    err_pb->set_error_code(transErrorCodeToRPC(err.code()));
                    if (j == i) {
                        err_pb->set_error_message(invalid_params ? err.ToString() :
                                                                   "input preparation failed: " + err.ToString());
                    } else if (invalid_params) {
                        err_pb->set_error_message("batch aborted due to invalid parameters at index "
                                                  + std::to_string(i));
                    } else {
                        err_pb->set_error_message("batch aborted due to input preparation failure at index "
                                                  + std::to_string(i));
                    }
                }
                return grpc::Status::OK;
            }
            inputs.push_back(input);
        }

        if (!engine_) {
            for (int i = 0; i < batch_size; ++i) {
                mark_item_error(i, ErrorCode::EXECUTION_EXCEPTION, "Batch engine is unavailable", "BusinessError");
                auto* error_info = response->add_results()->mutable_error_info();
                error_info->set_error_code(transErrorCodeToRPC(ErrorCode::EXECUTION_EXCEPTION));
                error_info->set_error_message("LocalRpcServer engine is not initialized");
            }
            return grpc::Status::OK;
        }

        // Admit each request before enqueue so an early Cancel is a fence, not
        // a successful no-op. Rejected/canceled items must not abort their siblings.
        cancel_handles.resize(batch_size);
        std::vector<ErrorInfo>                      admission_errors(batch_size, ErrorInfo::OkStatus());
        std::vector<std::shared_ptr<GenerateInput>> active_inputs;
        std::vector<size_t>                         active_indices;
        streams.resize(batch_size);
        std::vector<bool> enqueue_successes(batch_size, false);
        for (int i = 0; i < batch_size; ++i) {
            if (cancel_registry) {
                const auto timeout = normalizeRpcTimeoutMs(request->inputs(i).generate_config().timeout_ms(),
                                                           maga_init_params_.pd_sep_config.max_rpc_timeout_ms);
                admission_errors[i] =
                    cancel_registry->admit(request->inputs(i), "", "", currentTimeMs() + timeout, cancel_handles[i]);
            }
            if (admission_errors[i].ok()) {
                active_inputs.push_back(inputs[i]);
                active_indices.push_back(i);
            }
        }
        if (!active_inputs.empty()) {
            auto enqueue_result = engine_->enqueueMultiple(active_inputs);
            if (enqueue_result.first.size() != active_inputs.size()
                || enqueue_result.second.size() != active_inputs.size()) {
                BatchStreamCleanupGuard invalid_enqueue_cleanup(enqueue_result.second);
                throw std::runtime_error("enqueueMultiple result size mismatch");
            }
            for (size_t j = 0; j < active_indices.size(); ++j) {
                const auto i         = active_indices[j];
                enqueue_successes[i] = enqueue_result.first[j];
                streams[i]           = enqueue_result.second[j];
                if (cancel_handles[i] && streams[i]) {
                    meta_->enqueue(cancel_handles[i]->identity, streams[i]);
                    cancel_registry->attach(cancel_handles[i], streams[i]);
                }
            }
        }

        // collectStreamOutput is currently SERIAL: streams[0] must finish before streams[1] is drained.
        // For batch decode this is bounded (all streams advance together), but TODO: parallelize for
        // mixed-length batches.
        for (int i = 0; i < (int)streams.size(); i++) {
            if (admission_errors[i].ok() && !streams[i]) {
                throw std::runtime_error("enqueueMultiple returned a null stream at index " + std::to_string(i));
            }
            auto* result = response->add_results();
            if (!enqueue_successes[i]) {
                auto error = admission_errors[i].ok() ? streams[i]->statusInfo() : admission_errors[i];
                if (error.ok()) {
                    error = {ErrorCode::EXECUTION_EXCEPTION,
                             "enqueueMultiple rejected input at index " + std::to_string(i)};
                }
                const char* error_type =
                    !streams[i] && error.code() == ErrorCode::CANCELLED ? "Cancelled" : "BusinessError";
                mark_item_error(i, error.code(), "Batch enqueue was rejected", error_type);
                auto* error_info = result->mutable_error_info();
                error_info->set_error_code(transErrorCodeToRPC(error.code()));
                error_info->set_error_message(error.ToString());
                stream_cleanup_guard.markHandled(static_cast<size_t>(i));
                recordBatchItemCompletion(item_guard(i), streams[i], *inputs[i], false, error_type);
                continue;
            }

            GenerateOutputs last_outputs;
            auto            err = collectStreamOutput(context, streams[i], inputs[i], last_outputs);
            stream_cleanup_guard.markHandled(static_cast<size_t>(i));
            const char* error_type =
                err.ok() ? nullptr : (err.code() == ErrorCode::CANCELLED ? "Cancelled" : "BusinessError");
            if (!err.ok()) {
                mark_item_error(i, err.code(), "Batch request failed", error_type);
                auto* err_pb = result->mutable_error_info();
                err_pb->set_error_code(transErrorCodeToRPC(err.code()));
                err_pb->set_error_message(err.ToString());
            } else {
                auto* output_pb = result->mutable_final_output();
                QueryConverter::transResponse(output_pb,
                                              &last_outputs,
                                              inputs[i]->generate_config->aux_info,
                                              maga_init_params_.misc_config.aux_string,
                                              streams[i]->specialTokens().eos_token_id);
            }
            recordBatchItemCompletion(item_guard(i), streams[i], *inputs[i], err.ok(), error_type);
        }

        stream_cleanup_guard.dismiss();
        RTP_LLM_LOG_INFO("batch generate done, batch_size=%d", batch_size);
        return grpc::Status::OK;
    } catch (const std::exception& e) {
        const std::string error_message = "BatchGenerateCall failed with exception: " + std::string(e.what());
        const int         batch_size    = request ? request->inputs_size() : 0;
        RTP_LLM_LOG_ERROR("%s, batch_size=%d", error_message.c_str(), batch_size);
        if (response == nullptr) {
            return rpc_status = serializeErrorMsg("unknown", ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, error_message));
        }
        response->clear_results();
        for (int i = 0; i < batch_size; ++i) {
            mark_item_error(i, ErrorCode::EXECUTION_EXCEPTION, "Batch handler failed", "BusinessError");
            auto* error_info = response->add_results()->mutable_error_info();
            error_info->set_error_code(transErrorCodeToRPC(ErrorCode::EXECUTION_EXCEPTION));
            error_info->set_error_message(error_message);
        }
        return grpc::Status::OK;
    } catch (...) {
        const std::string error_message = "BatchGenerateCall failed with unknown exception";
        const int         batch_size    = request ? request->inputs_size() : 0;
        RTP_LLM_LOG_ERROR("%s, batch_size=%d", error_message.c_str(), batch_size);
        if (response == nullptr) {
            return rpc_status = serializeErrorMsg("unknown", ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, error_message));
        }
        response->clear_results();
        for (int i = 0; i < batch_size; ++i) {
            mark_item_error(i, ErrorCode::EXECUTION_EXCEPTION, "Batch handler failed", "BusinessError");
            auto* error_info = response->add_results()->mutable_error_info();
            error_info->set_error_code(transErrorCodeToRPC(ErrorCode::EXECUTION_EXCEPTION));
            error_info->set_error_message(error_message);
        }
        return grpc::Status::OK;
    }
}

grpc::Status
LocalRpcServer::GetCacheStatus(grpc::ServerContext* context, const CacheVersionPB* request, CacheStatusPB* response) {
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_DEBUG("receive cacheStatus rpc request from client: %s, request cache version: [%d]",
                      context->peer().c_str(),
                      request->latest_cache_version());
    if (engine_) {
        const auto health = engine_->checkHealth();
        if (!health.ok()) {
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, health.ToString());
        }
    }
    KVCacheInfo cache_status = getCacheStatusInfo(request->latest_cache_version(), request->need_cache_keys());
    response->set_available_kv_cache(cache_status.available_kv_cache);
    response->set_total_kv_cache(cache_status.total_kv_cache);
    response->set_block_size(cache_status.block_size);
    response->set_version(cache_status.version);
    auto* cache_map = response->mutable_cache_keys();
    for (const auto& key : cache_status.cached_keys) {
        (*cache_map)[static_cast<int64_t>(key)] = true;
    }
    return grpc::Status::OK;
}

namespace {
int maxStartupWarmupInputTokens(const EngineInitParams& params, const std::shared_ptr<KVCacheManager>& cache_manager) {
    if (!cache_manager) {
        return 0;
    }
    const int     reserve = NormalEngine::calculateReserveStep(params);
    const int64_t limit   = std::min<int64_t>(params.model_config_.max_seq_len, std::numeric_limits<int>::max());
    return limit > std::max(1, reserve) ?
               cache_manager->maxWarmupInputTokens(static_cast<int>(warmUpInputLength(limit, reserve)), reserve) :
               0;
}
}  // namespace

grpc::Status LocalRpcServer::runStartupPrefillWarmup(grpc::ServerContext* context, const StartupPrefillWarmupRequestPB& request) {
    const auto& params = maga_init_params_;
    if (params.pd_sep_config.role_type != RoleType::PREFILL || params.model_config_.model_type != "glm_5"
        || !params.runtime_config.warm_up || !params.runtime_config.model_warm_up) {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "GLM5 Prefill startup warmup is disabled");
    }
    const auto gate = autil::EnvUtil::getEnv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE", std::string());
    if (gate.empty() || ::access(gate.c_str(), F_OK) == 0 || errno != ENOENT) {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "Prefill startup gate is not active");
    }
    const auto peer = context ? endpointHost(context->peer()) : std::string();
    if (peer != "127.0.0.1" && peer != "::1" && !isConfiguredWorkerPeer(context)) {
        return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, "Prefill startup warmup requires a worker peer");
    }
    const auto now = std::chrono::system_clock::now();
    const auto deadline = std::min(context->deadline(), now + std::chrono::milliseconds(kDefaultRpcTimeoutMs));
    const auto timeout_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (timeout_ms <= 0) {
        return grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "Prefill startup warmup deadline expired");
    }
    if (request.input_tokens() <= 0) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Prefill warmup requires a positive input length");
    }
    const auto& model = params.model_config_;
    const auto input_vocab_size = model.input_vocab_size ? model.input_vocab_size : model.vocab_size;
    if (!engine_ || input_vocab_size <= 0) {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "Prefill model is not initialized");
    }
    const auto key = std::to_string(request.request_id());
    if (request.input_tokens() > maxStartupWarmupInputTokens(params, engine_->getCacheManager())) {
        return serializeErrorMsg(key, {ErrorCode::EXCEEDS_KV_CACHE_MAX_LEN, "Prefill warmup exceeds available KV"});
    }
    BatchGenerateInputPB batch;
    auto* input = batch.add_inputs();
    input->set_request_id(request.request_id());
    input->set_start_time(currentTimeUs());
    const int warmup_token_id = static_cast<int>(std::min<int64_t>(100, input_vocab_size - 1));
    input->mutable_token_ids()->Resize(request.input_tokens(), warmup_token_id);
    auto* config = input->mutable_generate_config();
    config->set_prefill_only(true);
    config->set_num_beams(1);
    config->set_num_return_sequences(1);
    config->set_repetition_penalty(1.0f);
    config->set_timeout_ms(static_cast<int32_t>(timeout_ms));
    config->mutable_aux_info()->set_value(true);

    BatchGenerateOutputsPB outputs;
    auto status = generateLocalBatch(context, &batch, &outputs, nullptr);
    if (!status.ok()) {
        return status;
    }
    if (outputs.results_size() == 1) {
        const auto& result = outputs.results(0);
        if (result.has_error_info()) {
            return serializeErrorMsg(key, {transRPCErrorCode(result.error_info().error_code()), result.error_info().error_message()});
        }
        const auto& out = result.final_output().flatten_output();
        if (out.finished_size() == 1 && out.finished(0) && out.aux_info_size() == 1
            && out.aux_info(0).input_len() >= request.input_tokens() && out.aux_info(0).output_len() == 0) {
            return grpc::Status::OK;
        }
    }
    return serializeErrorMsg(key, {ErrorCode::EXECUTION_EXCEPTION, "Prefill warmup did not return a completed prompt"});
}

grpc::Status LocalRpcServer::GetWorkerStatus(grpc::ServerContext*   context,
                                             const StatusVersionPB* request,
                                             WorkerStatusPB*        response) {
    RTP_LLM_PROFILE_FUNCTION();
    int64_t request_begin_time_us   = currentTimeUs();
    int64_t latest_finished_version = request->latest_finished_version();
    RTP_LLM_LOG_DEBUG(
        "receive workerStatus rpc request from client: %s, latest_finished_version: %ld, config role_type: %d",
        context->peer().c_str(),
        latest_finished_version,
        maga_init_params_.pd_sep_config.role_type);

    WorkerStatusInfo status_info              = getWorkerStatusInfo(latest_finished_version);
    int64_t          request_after_ws_time_us = currentTimeUs();
    RTP_LLM_LOG_DEBUG("getWorkerStatusInfo took %ld us", request_after_ws_time_us - request_begin_time_us);

    const auto& engine_schedule_info = status_info.engine_schedule_info;
    // Field 1 is consumed as an opaque string by legacy Masters, whose role
    // codes are "RoleType.PREFILL" etc. Keep that exact spelling while the
    // typed field 20 is rolled out.
    response->set_role("RoleType." + roleTypeToString(status_info.role));
    response->set_role_type(static_cast<RoleTypePB>(status_info.role));

    for (const auto& task : engine_schedule_info.running_task_info_list) {
        TaskInfoPB* task_info = response->add_running_task_info();
        task_info->set_request_id(task.request_id);
        task_info->set_prefix_length(task.prefix_length);
        task_info->set_input_length(task.input_length);
        task_info->set_waiting_time_ms(task.waiting_time_ms);
        task_info->set_iterate_count(task.iterate_count);
        task_info->set_end_time_ms(task.end_time_ms);
        task_info->set_dp_rank(status_info.dp_rank);
        task_info->set_phase(static_cast<::TaskPhase>(task.phase));
        task_info->set_is_waiting(task.phase != rtp_llm::TaskPhase::RUNNING);
        task_info->set_batch_id(task.batch_id);
        task_info->set_execution_time_ms(task.execution_time_ms);
        task_info->set_priority_preemption_progress(
            static_cast<PriorityPreemptionProgressPB>(task.priority_preemption_progress));
        if (task.error_code != 0) {
            task_info->mutable_error_info()->set_error_code(task.error_code);
            task_info->mutable_error_info()->set_error_message(task.error_message);
        }
    }

    for (const auto& task : engine_schedule_info.finished_task_info_list) {
        TaskInfoPB* task_info = response->add_finished_task_list();
        task_info->set_request_id(task.request_id);
        task_info->set_prefix_length(task.prefix_length);
        task_info->set_input_length(task.input_length);
        task_info->set_waiting_time_ms(task.waiting_time_ms);
        task_info->set_iterate_count(task.iterate_count);
        task_info->set_end_time_ms(task.end_time_ms);
        task_info->set_dp_rank(status_info.dp_rank);
        task_info->set_phase(static_cast<::TaskPhase>(task.phase));
        task_info->set_is_waiting(task.phase != rtp_llm::TaskPhase::RUNNING);
        task_info->set_batch_id(task.batch_id);
        task_info->set_execution_time_ms(task.execution_time_ms);
        task_info->set_priority_preemption_progress(
            static_cast<PriorityPreemptionProgressPB>(task.priority_preemption_progress));
        if (task.error_code != 0) {
            task_info->mutable_error_info()->set_error_code(task.error_code);
            task_info->mutable_error_info()->set_error_message(task.error_message);
        }
    }

    response->set_dp_size(status_info.dp_size);
    response->set_tp_size(status_info.tp_size);
    response->set_status_version(status_info.status_version);
    response->set_latest_finished_version(status_info.latest_finished_version);
    response->set_alive(status_info.alive);
    response->set_precision(status_info.precision);
    response->set_dp_rank(status_info.dp_rank);
    response->set_max_seq_len(maga_init_params_.model_config_.max_seq_len);
    const auto& runtime_config = maga_init_params_.runtime_config;
    const auto& fifo_config    = runtime_config.fifo_scheduler_config;
    auto        batch_tokens   = fifo_config.max_batch_tokens_size;
    const bool  uses_fifo =
        maga_init_params_.parallelism_config.pp_size <= 1 && !runtime_config.use_batch_decode_scheduler
        && !(maga_init_params_.pd_sep_config.role_type == RoleType::PDFUSION
             && parsePDFusionSchedulerMode(fifo_config.pdfusion_scheduler_mode) == PDFusionSchedulerMode::RATIO);
    if (uses_fifo && fifo_config.max_batch_kv_len > 0) {
        // Legacy planners have one compute cap and use a full-prompt rectangle.
        // Bounding it by both FIFO sums is conservative; physical KV stays separate
        // so an oversized head request can still run alone. Negative T becomes
        // an unsigned limit in FIFO; zero T permits only the singleton fast path.
        batch_tokens = batch_tokens < 0 ? fifo_config.max_batch_kv_len :
                                          std::max<int64_t>(1, std::min(batch_tokens, fifo_config.max_batch_kv_len));
    }
    response->set_max_batch_tokens_size(batch_tokens);
    auto kv_info = status_info.alive ? engine_->getCacheStatusInfo(-1, false) : KVCacheInfo{};
    response->set_available_kv_cache(kv_info.available_kv_cache);
    response->set_total_kv_cache(kv_info.total_kv_cache);
    auto       group_mode    = KV_CACHE_GROUP_MODE_UNSPECIFIED;
    const auto cache_manager = engine_->getCacheManager();
    if (request->include_warmup_input_limit()) {
        response->set_max_warmup_input_tokens(maxStartupWarmupInputTokens(maga_init_params_, cache_manager));
    }
    if (cache_manager && cache_manager->cacheConfig().groupNums() > 0) {
        for (const auto& group : cache_manager->cacheConfig().topology().groups()) {
            // Match the HBM publisher's eligibility, including its exact tag exclusions.
            if (!cacheGroupPublishesEvents(group.policy)
                || group.policy.memory_placement != CacheMemoryPlacement::DEVICE || group.tag == "csa_state"
                || group.tag == "swa_kv") {
                continue;
            }
            if (group.policy.group_type == CacheGroupType::LINEAR) {
                group_mode = KV_CACHE_GROUP_MODE_WITH_MAMBA;
                break;
            }
            group_mode = KV_CACHE_GROUP_MODE_FULL_ATTENTION_ONLY;
        }
    }
    response->set_kv_cache_group_mode(group_mode);
    reportWorkerStatusTime(request_begin_time_us, request_after_ws_time_us);
    return grpc::Status::OK;
}

WorkerStatusInfo LocalRpcServer::getWorkerStatusInfo(int64_t latest_finished_version) {
    WorkerStatusInfo status_info;
    status_info.engine_schedule_info    = getEngineScheduleInfo(latest_finished_version);
    status_info.role                    = maga_init_params_.pd_sep_config.role_type;
    status_info.dp_size                 = maga_init_params_.parallelism_config.dp_size;
    status_info.tp_size                 = maga_init_params_.parallelism_config.tp_size;
    status_info.dp_rank                 = maga_init_params_.parallelism_config.dp_rank;
    status_info.status_version          = currentTimeUs();
    status_info.latest_finished_version = status_info.engine_schedule_info.latest_finished_version;
    status_info.alive                   = !engine_ || engine_->checkHealth().ok();
    auto quant_method                   = maga_init_params_.model_config_.quant_algo.getQuantMethod();

    switch (quant_method) {
        case QuantMethod::WeightOnlyPerCol:
            status_info.precision = "WeightOnlyPerCol";
            break;
        case QuantMethod::GptQ:
            status_info.precision = "GptQ";
            break;
        case QuantMethod::Awq:
            status_info.precision = "Awq";
            break;
        case QuantMethod::SmoothQuant:
            status_info.precision = "SmoothQuant";
            break;
        case QuantMethod::OmniQuant:
            status_info.precision = "OmniQuant";
            break;
        case QuantMethod::PerTensorQuant:
            status_info.precision = "PerTensorQuant";
            break;
        case QuantMethod::FP8Quant:
            status_info.precision = "FP8Quant";
            break;
        case QuantMethod::FP8PTPC:
            status_info.precision = "FP8PTPC";
            break;
        case QuantMethod::W4A8INT4PTPC:
            status_info.precision = "W4A8INT4PTPC";
            break;
        case QuantMethod::W8A8INT8PTPC:
            status_info.precision = "W8A8INT8PTPC";
            break;
        case QuantMethod::None:
            status_info.precision = "FP16";
            break;
        default:
            RTP_LLM_LOG_ERROR("unknown quant method: %d", static_cast<int>(quant_method));
            status_info.precision = "UNKNOWN";
    }
    return status_info;
}

KVCacheInfo LocalRpcServer::getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) {
    int64_t     request_begin_time_us = currentTimeUs();
    const auto& cache_info            = engine_->getCacheStatusInfo(latest_version, need_cache_keys);
    reportCacheStatusTime(request_begin_time_us);
    return cache_info;
}

size_t LocalRpcServer::onflightRequestNum() {
    return onflight_requests_;
}

EngineScheduleInfo LocalRpcServer::getEngineScheduleInfo(int64_t latest_finished_version) {
    EngineScheduleInfo info               = meta_->getEngineScheduleInfo(latest_finished_version);
    auto               last_schedule_time = engine_->getLastScheduleTime();
    info.last_schedule_delta =
        std::max((int64_t)0, autil::TimeUtility::currentTimeInMilliSeconds() - last_schedule_time);
    return info;
}

grpc::Status LocalRpcServer::UpdateSchedulerInfo(grpc::ServerContext*                context,
                                                 const UpdateSchedulerInfoRequestPB* request,
                                                 EmptyPB*                            response) {
    const std::string scheduler_info = request->scheduler_info();
    const auto        status         = engine_->getScheduler().updateSchedulerInfo(scheduler_info);
    return status.ok() ? grpc::Status::OK :
                         grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, std::string(status.message()));
}

grpc::Status LocalRpcServer::InsertKVCache(grpc::ServerContext*          context,
                                           const InsertKVCacheRequestPB* request,
                                           InsertKVCacheResponsePB*      response) {
    RTP_LLM_PROFILE_FUNCTION();
    const auto& kv_cache_config = maga_init_params_.kv_cache_config;
    if (!kv_cache_config.enable_synthetic_kv_cache) {
        return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, "InsertKVCache requires enable_synthetic_kv_cache");
    }
    if (kv_cache_config.synthetic_kv_cache_auth_token.empty()
        || !constantTimeEquals(request->auth_token(), kv_cache_config.synthetic_kv_cache_auth_token)) {
        return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "InsertKVCache authentication failed");
    }
    if (!engine_) {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "Engine is not initialized");
    }
    std::vector<int32_t> token_ids(request->token_ids().begin(), request->token_ids().end());
    auto                 result_or = engine_->insertKVCache(token_ids, request->auth_token());
    if (!result_or.ok()) {
        const auto&      status = result_or.status();
        grpc::StatusCode code   = grpc::StatusCode::INTERNAL;
        switch (status.code()) {
            case absl::StatusCode::kInvalidArgument:
                code = grpc::StatusCode::INVALID_ARGUMENT;
                break;
            case absl::StatusCode::kPermissionDenied:
                code = grpc::StatusCode::PERMISSION_DENIED;
                break;
            case absl::StatusCode::kUnauthenticated:
                code = grpc::StatusCode::UNAUTHENTICATED;
                break;
            case absl::StatusCode::kFailedPrecondition:
                code = grpc::StatusCode::FAILED_PRECONDITION;
                break;
            case absl::StatusCode::kResourceExhausted:
                code = grpc::StatusCode::RESOURCE_EXHAUSTED;
                break;
            case absl::StatusCode::kUnimplemented:
                code = grpc::StatusCode::UNIMPLEMENTED;
                break;
            default:
                break;
        }
        return grpc::Status(code, std::string(status.message()));
    }
    response->set_inserted_tokens(static_cast<int64_t>(result_or->inserted_tokens));
    response->set_inserted_blocks(static_cast<int64_t>(result_or->inserted_blocks));
    response->set_already_cached_tokens(static_cast<int64_t>(result_or->already_cached_tokens));
    return grpc::Status::OK;
}

grpc::Status
LocalRpcServer::SetLogLevel(grpc::ServerContext* context, const SetLogLevelRequestPB* request, EmptyPB* response) {
    std::string log_level_str = request->log_level();
    uint32_t    log_level     = alog::LOG_LEVEL_INFO;
    if (log_level_str == "INFO" || log_level_str == "info") {
        log_level = alog::LOG_LEVEL_INFO;
    } else if (log_level_str == "WARNING" || log_level_str == "warning") {
        log_level = alog::LOG_LEVEL_WARN;
    } else if (log_level_str == "DEBUG" || log_level_str == "debug") {
        log_level = alog::LOG_LEVEL_DEBUG;
    } else if (log_level_str == "TRACE" || log_level_str == "trace") {
        log_level = alog::LOG_LEVEL_TRACE1;
    } else {
        RTP_LLM_LOG_WARNING("set log level failed, unknown log level: %s", log_level_str.c_str());
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Invalid log_level format");
    }
    auto& logger = rtp_llm::Logger::getEngineLogger();
    logger.setBaseLevel(log_level);
    return grpc::Status::OK;
}

grpc::Status
LocalRpcServer::StartProfile(grpc::ServerContext* context, const StartProfileRequestPB* request, EmptyPB* response) {
    (void)response;
    RTP_LLM_LOG_INFO("start_profile from %s start_step=%d num_steps=%d enable_all_rank=%d",
                     context->peer().c_str(),
                     request->start_step(),
                     request->num_steps(),
                     int(request->enable_all_rank()));
    if (!request->enable_all_rank()) {
        engine_->startTimelineProfiling(
            request->trace_name(), request->start_step(), request->num_steps(), request->profile_light());
        return grpc::Status::OK;
    }
    if (maga_init_params_.parallelism_config.tp_rank != 0) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "enable_all_rank start_profile must be sent to tp_rank 0");
    }
    const auto& worker_addrs = maga_init_params_.runtime_config.shutdown_worker_grpc_addrs;
    const auto  world_size   = maga_init_params_.parallelism_config.world_size;
    if (worker_addrs.empty() && world_size == 1) {
        engine_->startTimelineProfiling(
            request->trace_name(), request->start_step(), request->num_steps(), request->profile_light());
        return grpc::Status::OK;
    }
    if (worker_addrs.size() != size_t(world_size)) {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                            "enable_all_rank start_profile requires all world worker addresses: expected "
                                + std::to_string(world_size) + ", got " + std::to_string(worker_addrs.size()));
    }

    // Reuse the RPC pool and completion thread across profiling requests.
    std::call_once(world_broadcaster_init_, [this] {
        auto broadcaster = std::make_unique<BroadcastManager>(maga_init_params_.runtime_config.shutdown_worker_grpc_addrs);
        if (broadcaster->init()) {
            world_broadcaster_ = std::move(broadcaster);
        }
    });
    if (!world_broadcaster_) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "failed to initialize world profiler broadcaster");
    }

    std::vector<StartProfileInternalRequestPB> requests(world_broadcaster_->workerNum());
    for (auto& internal_request : requests) {
        internal_request.set_trace_name(request->trace_name());
        internal_request.set_start_step(request->start_step());
        internal_request.set_num_steps(request->num_steps());
        internal_request.set_profile_light(request->profile_light());
    }
    auto rpc_call = [](const std::shared_ptr<RpcService::Stub>&    stub,
                       const std::shared_ptr<grpc::ClientContext>& context,
                       const StartProfileInternalRequestPB&        internal_request,
                       grpc::CompletionQueue*                      completion_queue) {
        return stub->AsyncStartProfileInternal(context.get(), internal_request, completion_queue);
    };
    auto broadcast_result = world_broadcaster_->broadcast<StartProfileInternalRequestPB, EmptyPB>(
        requests, /*timeout_ms=*/3000, rpc_call, std::nullopt, "profiling", /*fatal_on_error=*/false);
    if (!broadcast_result) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "failed to broadcast start_profile_internal to world group");
    }
    broadcast_result->waitDone(/*timeout_ms=*/0, /*fatal_on_error=*/false);
    if (!broadcast_result->success()) {
        return grpc::Status(
            broadcast_result->deadlineExceeded() ? grpc::StatusCode::DEADLINE_EXCEEDED : grpc::StatusCode::INTERNAL,
            "broadcast start_profile_internal to world group failed: " + broadcast_result->failureSummary());
    }
    return grpc::Status::OK;
}

grpc::Status LocalRpcServer::StartProfileInternal(grpc::ServerContext*                 context,
                                                  const StartProfileInternalRequestPB* request,
                                                  EmptyPB*                             response) {
    (void)response;
    RTP_LLM_LOG_INFO("start_profile_internal from %s start_step=%d num_steps=%d",
                     context->peer().c_str(),
                     request->start_step(),
                     request->num_steps());
    engine_->startTimelineProfiling(
        request->trace_name(), request->start_step(), request->num_steps(), request->profile_light());
    return grpc::Status::OK;
}

grpc::Status LocalRpcServer::authorizeTorchAllocatorDump(const TorchAllocatorDumpRequestPB& request) const {
    if (!torch_allocator_dump_enabled_) {
        return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, "allocator dump unavailable");
    }
    if (torch_allocator_dump_auth_token_.empty()
        || !constantTimeEquals(request.auth_token(), torch_allocator_dump_auth_token_)) {
        return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "allocator dump authentication failed");
    }
    if (!validAllocatorDumpId(request.dump_id())) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid allocator dump id");
    }
    return grpc::Status::OK;
}

grpc::Status LocalRpcServer::authorizeTorchAllocatorDumpInternal(grpc::ServerContext*               context,
                                                                 const TorchAllocatorDumpRequestPB& request) const {
    const auto authorization = authorizeTorchAllocatorDump(request);
    if (!authorization.ok()) {
        return authorization;
    }
    const auto& parallelism_config = maga_init_params_.parallelism_config;
    if ((parallelism_config.tp_size <= 1 && parallelism_config.pp_size <= 1)
        || !isConfiguredWorkerPeer(context)) {
        return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, "allocator dump internal fanout denied");
    }
    return grpc::Status::OK;
}

bool LocalRpcServer::isConfiguredWorkerPeer(grpc::ServerContext* context) const {
    if (context == nullptr) {
        return false;
    }
    const auto peer_host = endpointHost(context->peer());
    if (peer_host.empty()) {
        return false;
    }
    return std::any_of(maga_init_params_.runtime_config.worker_grpc_addrs.begin(),
                       maga_init_params_.runtime_config.worker_grpc_addrs.end(),
                       [&peer_host](const std::string& worker_addr) { return endpointHost(worker_addr) == peer_host; });
}

grpc::Status
LocalRpcServer::beginTorchAllocatorDump(const std::string& dump_id, bool internal_fanout, bool* owns_admission) {
    std::lock_guard<std::mutex> lock(torch_allocator_dump_mutex_);
    if (owns_admission != nullptr) {
        *owns_admission = false;
    }
    if (internal_fanout && torch_allocator_dump_in_progress_ && torch_allocator_dump_active_started_by_public_
        && !torch_allocator_dump_active_internal_started_ && torch_allocator_dump_active_id_ == dump_id) {
        torch_allocator_dump_active_internal_started_ = true;
        return grpc::Status::OK;
    }
    if (torch_allocator_dump_ids_.count(dump_id) != 0) {
        return grpc::Status(grpc::StatusCode::ALREADY_EXISTS, "allocator dump id has already been used");
    }
    if (torch_allocator_dump_in_progress_) {
        return grpc::Status(grpc::StatusCode::ABORTED, "allocator dump already in progress");
    }
    if (torch_allocator_dump_has_completed_) {
        const auto elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - torch_allocator_dump_last_completed_at_)
                .count();
        if (elapsed < torch_allocator_dump_cooldown_seconds_) {
            return grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "allocator dump cooldown active");
        }
    }
    if (torch_allocator_dump_id_order_.size() == kAllocatorDumpReplayHistoryMax) {
        torch_allocator_dump_ids_.erase(torch_allocator_dump_id_order_.front());
        torch_allocator_dump_id_order_.pop_front();
    }
    torch_allocator_dump_ids_.insert(dump_id);
    torch_allocator_dump_id_order_.push_back(dump_id);
    torch_allocator_dump_in_progress_              = true;
    torch_allocator_dump_active_started_by_public_ = !internal_fanout;
    torch_allocator_dump_active_internal_started_  = false;
    torch_allocator_dump_active_id_                = dump_id;
    if (owns_admission != nullptr) {
        *owns_admission = true;
    }
    return grpc::Status::OK;
}

void LocalRpcServer::finishTorchAllocatorDump() {
    std::lock_guard<std::mutex> lock(torch_allocator_dump_mutex_);
    torch_allocator_dump_in_progress_              = false;
    torch_allocator_dump_has_completed_            = true;
    torch_allocator_dump_active_started_by_public_ = false;
    torch_allocator_dump_active_internal_started_  = false;
    torch_allocator_dump_active_id_.clear();
    torch_allocator_dump_last_completed_at_ = std::chrono::steady_clock::now();
}

grpc::Status LocalRpcServer::aggregateTorchAllocatorDumpResults(const std::string&                             dump_id,
                                                                const std::vector<TorchAllocatorDumpResultPB>& results,
                                                                TorchAllocatorDumpResponsePB* response) const {
    for (const auto& result : results) {
        if (result.dump_id() != dump_id) {
            response->Clear();
            RTP_LLM_LOG_WARNING("allocator dump response id mismatch expected=%s actual=%s world_rank=%ld",
                                dump_id.c_str(),
                                result.dump_id().c_str(),
                                result.world_rank());
            return grpc::Status(grpc::StatusCode::DATA_LOSS, "allocator dump response id mismatch");
        }
    }
    for (const auto& result : results) {
        response->add_results()->CopyFrom(result);
    }
    return grpc::Status::OK;
}

TorchAllocatorDumpResultPB LocalRpcServer::dumpTorchAllocatorOnCurrentProcess(const std::string& dump_id) {
    const auto&                parallelism_config = maga_init_params_.parallelism_config;
    TorchAllocatorDumpResultPB result;
    result.set_world_rank(parallelism_config.world_rank);
    result.set_dp_rank(parallelism_config.dp_rank);
    result.set_tp_rank(parallelism_config.tp_rank);
    result.set_local_rank(parallelism_config.local_rank);
    result.set_pid(getpid());
    result.set_dump_id(dump_id);

    auto output_path = dumpTorchCudaOomDiagnostics(parallelism_config.local_rank, dump_id);
    result.set_success(!output_path.empty());
    result.set_file_path(std::move(output_path));
    if (!result.success()) {
        result.set_error("allocator dump failed; see backend log");
    }
    return result;
}

grpc::Status LocalRpcServer::executeAdmittedTorchAllocatorDump(const TorchAllocatorDumpRequestPB& request,
                                                               TorchAllocatorDumpResponsePB*      response) {
    const auto& parallelism_config = maga_init_params_.parallelism_config;
    if (parallelism_config.tp_size <= 1 && parallelism_config.pp_size <= 1) {
        return aggregateTorchAllocatorDumpResults(
            request.dump_id(), {dumpTorchAllocatorOnCurrentProcess(request.dump_id())}, response);
    }
    if (!tp_broadcaster_) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "tp broadcaster unavailable for allocator dump");
    }

    std::vector<TorchAllocatorDumpRequestPB> requests(tp_broadcaster_->workerNum(), request);
    auto                                     rpc_call = [](const std::shared_ptr<RpcService::Stub>&    stub,
                       const std::shared_ptr<grpc::ClientContext>& context,
                       const TorchAllocatorDumpRequestPB&          internal_request,
                       grpc::CompletionQueue*                      completion_queue) {
        return stub->AsyncDumpTorchAllocatorInternal(context.get(), internal_request, completion_queue);
    };
    auto broadcast_result = tp_broadcaster_->broadcast<TorchAllocatorDumpRequestPB, TorchAllocatorDumpResultPB>(
        requests, /*timeout_ms=*/60000, rpc_call);
    if (!broadcast_result) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "failed to broadcast allocator dump to tp group");
    }
    try {
        broadcast_result->waitDone();
    } catch (const std::exception& exception) {
        RTP_LLM_LOG_WARNING(
            "allocator dump broadcast failed dump_id=%s: %s", request.dump_id().c_str(), exception.what());
        return grpc::Status(grpc::StatusCode::INTERNAL, "allocator dump broadcast failed");
    }
    if (!broadcast_result->success()) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "allocator dump broadcast to tp group failed");
    }
    return aggregateTorchAllocatorDumpResults(request.dump_id(), broadcast_result->responses(), response);
}

grpc::Status LocalRpcServer::DumpTorchAllocator(grpc::ServerContext*               context,
                                                const TorchAllocatorDumpRequestPB* request,
                                                TorchAllocatorDumpResponsePB*      response) {
    response->Clear();
    const auto authorization = authorizeTorchAllocatorDump(*request);
    if (!authorization.ok()) {
        RTP_LLM_LOG_WARNING("rejected dump_torch_allocator from %s", context->peer().c_str());
        return authorization;
    }
    RTP_LLM_LOG_INFO("dump_torch_allocator from %s dump_id=%s", context->peer().c_str(), request->dump_id().c_str());
    if (maga_init_params_.parallelism_config.tp_rank != 0) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "dump_torch_allocator must be sent to tp_rank 0");
    }
    const auto admission = beginTorchAllocatorDump(request->dump_id());
    if (!admission.ok()) {
        return admission;
    }

    try {
        const auto result = executeAdmittedTorchAllocatorDump(*request, response);
        finishTorchAllocatorDump();
        return result;
    } catch (...) {
        finishTorchAllocatorDump();
        throw;
    }
}

grpc::Status LocalRpcServer::DumpTorchAllocatorInternal(grpc::ServerContext*               context,
                                                        const TorchAllocatorDumpRequestPB* request,
                                                        TorchAllocatorDumpResultPB*        response) {
    response->Clear();
    const auto authorization = authorizeTorchAllocatorDumpInternal(context, *request);
    if (!authorization.ok()) {
        RTP_LLM_LOG_WARNING("rejected dump_torch_allocator_internal from %s", context->peer().c_str());
        return authorization;
    }
    bool       owns_admission = false;
    const auto admission      = beginTorchAllocatorDump(request->dump_id(), /*internal_fanout=*/true, &owns_admission);
    if (!admission.ok()) {
        return admission;
    }
    RTP_LLM_LOG_INFO(
        "dump_torch_allocator_internal from %s dump_id=%s", context->peer().c_str(), request->dump_id().c_str());
    try {
        response->CopyFrom(dumpTorchAllocatorOnCurrentProcess(request->dump_id()));
        if (owns_admission) {
            finishTorchAllocatorDump();
        }
        return grpc::Status::OK;
    } catch (...) {
        if (owns_admission) {
            finishTorchAllocatorDump();
        }
        throw;
    }
}

grpc::Status
LocalRpcServer::CheckHealth(grpc::ServerContext* context, const EmptyPB* request, CheckHealthResponsePB* response) {
    RTP_LLM_LOG_DEBUG("receive cacheStatus rpc request from client: %s", context->peer().c_str());
    if (engine_) {
        const auto health = engine_->checkHealth();
        if (!health.ok()) {
            response->set_health("UNHEALTHY");
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, health.ToString());
        }
    }
    response->set_health("OK");
    return grpc::Status::OK;
}

void LocalRpcServer::reportWorkerStatusTime(int64_t request_begin_time_us, int64_t request_after_ws_time_us) {
    RpcWorkerStatusMetricsCollector collector;
    collector.qps         = true;
    collector.total_rt_us = request_after_ws_time_us - request_begin_time_us;
    if (metrics_reporter_) {
        metrics_reporter_->report<RpcWorkerStatusMetrics, RpcWorkerStatusMetricsCollector>(nullptr, &collector);
    }
}

void LocalRpcServer::reportCacheStatusTime(int64_t request_begin_time_us) {
    RpcCacheStatusMetricsCollector collector;
    collector.qps         = true;
    collector.total_rt_us = (currentTimeUs() - request_begin_time_us);
    if (metrics_reporter_) {
        metrics_reporter_->report<RpcCacheStatusMetrics, RpcCacheStatusMetricsCollector>(nullptr, &collector);
    }
}

::grpc::Status LocalRpcServer::ExecuteFunction(::grpc::ServerContext*     context,
                                               const ::FunctionRequestPB* request,
                                               ::FunctionResponsePB*      response) {
    const auto failure_status = [&](grpc::StatusCode status_code, const std::string& message) {
        if (!request->has_p2p_request()) {
            return grpc::Status(status_code, message);
        }
        const auto& p2p_request = request->p2p_request();
        ErrorInfo   error(status_code == grpc::StatusCode::CANCELLED ?
                            ErrorCode::CANCELLED :
                            ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                        message);
        if (response->has_p2p_response() && response->p2p_response().error_code() != ErrorCodePB::NONE_ERROR) {
            error = ErrorInfo(transRPCErrorCode(response->p2p_response().error_code()),
                              response->p2p_response().error_message());
        }
        const std::string detail =
            "reporter_role=" + roleTypeToString(maga_init_params_.pd_sep_config.role_type)
            + " stage=ExecuteFunction tp_rank=" + std::to_string(maga_init_params_.parallelism_config.tp_rank)
            + " request_id=" + std::to_string(p2p_request.request_id()) + " unique_key=" + p2p_request.unique_key()
            + " type=" + std::to_string(p2p_request.type()) + ": " + error.ToString();
        RTP_LLM_LOG_WARNING("P2P ExecuteFunction rejected, request_id=%ld unique_key=%s type=%d peer=%s "
                            "grpc_code=%d error_code=%d error_name=%s error=%s",
                            p2p_request.request_id(),
                            p2p_request.unique_key().c_str(),
                            static_cast<int>(p2p_request.type()),
                            context->peer().c_str(),
                            static_cast<int>(status_code),
                            static_cast<int>(error.code()),
                            ErrorCodeToString(error.code()).c_str(),
                            detail.c_str());
        ErrorDetailsPB details;
        details.set_error_code(static_cast<int>(error.code()));
        details.set_error_message(detail);
        // Preserve the existing transport status and failure path; carry the worker cause in details.
        return grpc::Status(status_code, detail, details.SerializeAsString());
    };
    RTP_LLM_LOG_DEBUG("receive execute function request from client: %s, request: [%s]",
                      context->peer().c_str(),
                      request->DebugString().c_str());
    if (context->IsCancelled()) {
        RTP_LLM_LOG_WARNING("execute function failed, request is cancelled");
        return failure_status(grpc::StatusCode::CANCELLED, "request is cancelled");
    }
    if (!engine_) {
        RTP_LLM_LOG_WARNING("execute function failed, engine is null");
        return failure_status(grpc::StatusCode::INTERNAL, "engine is null");
    }

    auto cache_manager = engine_->getCacheManager();
    if (!cache_manager) {
        RTP_LLM_LOG_WARNING("execute function failed, cache manager is null");
        return failure_status(grpc::StatusCode::INTERNAL, "cache manager is null");
    }
    FunctionRequestPB bounded_request;
    if (request->has_remote_request()
        && (request->remote_request().op() == REMOTE_OPERATION_READ
            || request->remote_request().op() == REMOTE_OPERATION_WRITE)) {
        if (request->remote_request().timeout_ms() <= 0) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "remote task budget must be positive");
        }
        const auto remaining_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      context->deadline() - std::chrono::system_clock::now())
                                      .count();
        if (remaining_ms <= 0) {
            return grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "remote task expired before execution");
        }
        bounded_request.CopyFrom(*request);
        bounded_request.mutable_remote_request()->set_timeout_ms(
            std::min<int64_t>(request->remote_request().timeout_ms(), remaining_ms));
        request = &bounded_request;
    }
    if (!cache_manager->executeFunction(*request, *response)) {
        std::string request_case;
        if (request->has_mem_request()) {
            request_case = "mem_request";
        } else if (request->has_remote_request()) {
            request_case = "remote_request(trace_id=" + request->remote_request().trace_id() + ")";
        } else if (request->has_p2p_request()) {
            request_case = "p2p_request";
        } else {
            request_case = "unknown";
        }
        RTP_LLM_LOG_WARNING(
            "execute function failed, peer: %s, request_case: %s", context->peer().c_str(), request_case.c_str());
        const std::string error_msg = "execute function failed, request_case: " + request_case;
        return failure_status(grpc::StatusCode::INTERNAL, error_msg);
    }
    return grpc::Status::OK;
}

grpc::Status LocalRpcServer::SetPause(grpc::ServerContext* context, const EmptyPB* request, EmptyPB* response) {
    RTP_LLM_LOG_DEBUG("receive cacheStatus rpc request from client: %s", context->peer().c_str());
    engine_->pause();
    return grpc::Status::OK;
}

grpc::Status LocalRpcServer::SetRestart(grpc::ServerContext* context, const EmptyPB* request, EmptyPB* response) {
    RTP_LLM_LOG_DEBUG("receive cacheStatus rpc request from client: %s,", context->peer().c_str());
    engine_->restart();
    return grpc::Status::OK;
}

grpc::Status
LocalRpcServer::UpdateWeights(grpc::ServerContext* context, const UpdateWeightsRequestPB* request, EmptyPB* response) {
    RTP_LLM_LOG_DEBUG("Receive update weights request from: %s", context->peer().c_str());
    try {
        if (request->name().empty() || request->desc().empty() || request->method().empty()) {
            throw std::runtime_error("Missing required field(s) in request");
        }
        {
            py::gil_scoped_acquire acquire;
            py::dict               req;
            req["name"]   = request->name();
            req["desc"]   = request->desc();
            req["method"] = request->method();
            weight_manager_.attr("update")(req);
        }
        return grpc::Status::OK;
    } catch (const py::error_already_set& e) {
        PyObject *type, *value, *traceback;
        PyErr_Fetch(&type, &value, &traceback);
        std::string err_msg = value ? PyUnicode_AsUTF8(value) : "Unknown Python error";
        return {grpc::StatusCode::INTERNAL, "exception from python: " + err_msg};
    } catch (const std::exception& e) {
        return {grpc::StatusCode::INTERNAL, "exception from C++: " + std::string(e.what())};
    }
}
}  // namespace rtp_llm
