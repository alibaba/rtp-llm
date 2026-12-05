#pragma once
#include "grpc++/grpc++.h"
#include <pybind11/pybind11.h>
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/embedding_engine/EmbeddingEngine.h"
#include "rtp_llm/cpp/multimodal_processor/LocalMultimodalProcessor.h"
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/model_rpc/QueryConverter.h"
#include <iostream>
#include <memory>
#include <string>
#include <pybind11/pybind11.h>
#include <torch/extension.h>
using namespace pybind11;
namespace rtp_llm {

class EmbeddingRpcServiceImpl: public EmbeddingRpcService::Service {
public:
    explicit EmbeddingRpcServiceImpl(std::shared_ptr<EmbeddingEngine>     engine,
                                     py::object                           pyRenderer,
                                     py::object                           pyHandler,
                                     std::shared_ptr<MultimodalProcessor> mm_processor,
                                     bool                                 need_post_process):
        embedding_engine_(engine),
        pyRenderer_(pyRenderer),
        pyHandler_(pyHandler),
        mm_processor_(mm_processor),
        need_post_process_(need_post_process) {}
    explicit EmbeddingRpcServiceImpl() {};
    grpc::Status embedding(grpc::ServerContext* context, const EmbeddingInputPB* request, EmbeddingOutputPB* response);
    grpc::Status
    StartProfile(grpc::ServerContext* context, const StartProfileRequestPB* request, EmptyPB* response) override;
    grpc::Status health(grpc::ServerContext* context, const EmbeddingHealthRequestPB* request, EmptyPB* writer);

private:
    std::shared_ptr<EmbeddingEngine>     embedding_engine_ = nullptr;
    pybind11::object                     pyRenderer_;
    pybind11::object                     pyHandler_;
    std::shared_ptr<MultimodalProcessor> mm_processor_      = nullptr;
    bool                                 need_post_process_ = false;
};

/**
 * Lightweight RpcService adapter registered alongside EmbeddingRpcServiceImpl on the same
 * embedding gRPC port so FlexLB Master can poll WorkerStatusPB without any proto changes.
 */
class EmbeddingWorkerStatusRpcServiceImpl: public RpcService::Service {
public:
    explicit EmbeddingWorkerStatusRpcServiceImpl(std::shared_ptr<EmbeddingEngine> engine):
        embedding_engine_(std::move(engine)) {}

    grpc::Status GetWorkerStatus(grpc::ServerContext*   context,
                                 const StatusVersionPB* request,
                                 WorkerStatusPB*        response) override;

    grpc::Status GetCacheStatus(grpc::ServerContext*  context,
                                const CacheVersionPB* request,
                                CacheStatusPB*        response) override;

    grpc::Status CheckHealth(grpc::ServerContext*   context,
                             const EmptyPB*         request,
                             CheckHealthResponsePB* response) override;

private:
    std::shared_ptr<EmbeddingEngine> embedding_engine_ = nullptr;
};

}  // namespace rtp_llm
