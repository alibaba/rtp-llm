#pragma once

#include <memory>
#include "rtp_llm/cpp/model_rpc/TensorPbConvert.h"
#include <string>
#include <vector>
#include <torch/python.h>

#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/MMTransportMode.h"
#include "rtp_llm/cpp/model_rpc/MultimodalPbConverter.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalProcessor.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalTypes.h"
#include "rtp_llm/cpp/multimodal_processor/transport/MMRemoteOutputTransportFactory.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace py = pybind11;

namespace rtp_llm {

class RemoteMultimodalProcessor: public MultimodalProcessor {
public:
    bool supportsDeferredPrefill() const override {
        return true;
    }

    // Keep the legacy EmbeddingCppEngine path on its existing inline gRPC data plane.
    RemoteMultimodalProcessor(const MMModelConfig&         mm_model_config,
                              int64_t                      max_seq_len,
                              kmonitor::MetricsReporterPtr metrics_reporter = nullptr):
        RemoteMultimodalProcessor(mm_model_config, max_seq_len, grpcOnlyTransportConfig(), metrics_reporter) {
        startTransport();
    }

    RemoteMultimodalProcessor(const MMModelConfig&         mm_model_config,
                              int64_t                      max_seq_len,
                              const MMTransportConfig&     transport_config,
                              kmonitor::MetricsReporterPtr metrics_reporter = nullptr,
                              int                          device_id        = -1):
        MultimodalProcessor(py::none(), mm_model_config, max_seq_len, metrics_reporter),
        transport_config_(transport_config),
        device_id_(device_id) {}

    void startTransport() override {
        if (!output_transport_) {
            output_transport_ = createMMRemoteOutputTransport(transport_config_, metrics_reporter_, device_id_);
        }
    }

    ErrorResult<MultimodalOutput> MultimodalEmbedding(const std::vector<MultimodalInput>& mm_inputs,
                                                      const std::string&                  ip_port,
                                                      int64_t                             request_id,
                                                      grpc::ServerContext*                server_context,
                                                      std::optional<bool>) override {
        if (ip_port.empty()) {
            return ErrorInfo(ErrorCode::MM_EMPTY_ENGINE_ERROR, "ip:port is empty in remote multimodal processing");
        }
        auto request = MultimodalPbConverter::inputsToPb(mm_inputs, request_id);
        return output_transport_->fetch(ip_port, request, server_context);
    }

    ErrorResult<MultimodalOutput> MultimodalEmbeddingFromRpc(const MultimodalInputsPB& inputs,
                                                             const std::string&        ip_port,
                                                             int64_t                   request_id,
                                                             grpc::ServerContext*      server_context,
                                                             DeferredMMRpc*            deferred = nullptr) override {
        if (ip_port.empty()) {
            return ErrorInfo(ErrorCode::MM_EMPTY_ENGINE_ERROR, "ip:port is empty in remote multimodal processing");
        }
        auto request = inputs;
        request.set_request_id(request_id);
        // The receiving transport advertises its own RDMA capability.
        request.clear_support_rdma();
        // Generate RPCs only accept media references.
        for (auto& item : *request.mutable_multimodal_inputs()) {
            item.clear_multimodal_tensor();
        }
        return output_transport_->fetch(ip_port, request, server_context, deferred);
    }

    ErrorResult<MultimodalOutput> V41MultimodalEmbedding(const V41RequestInputs& inputs,
                                                         const std::string&      ip_port,
                                                         int64_t                 timeout_ms,
                                                         int64_t                 request_id,
                                                         grpc::ServerContext*    server_context) override {
        MultimodalInputsPB request;
        request.set_timeout_ms(timeout_ms);
        request.set_request_id(request_id);
        auto* typed = request.mutable_v41_inputs();
        typed->set_schema_version(1);
        auto token_types = inputs.token_types.to(torch::kCPU).to(torch::kInt32).contiguous();
        auto image_mask  = inputs.image_mask.to(torch::kCPU).to(torch::kBool).contiguous();
        for (int64_t index = 0; index < token_types.numel(); ++index) {
            typed->add_token_types(token_types.data_ptr<int32_t>()[index]);
        }
        for (int64_t index = 0; index < image_mask.numel(); ++index) {
            typed->add_image_mask(image_mask.data_ptr<bool>()[index]);
        }
        for (const auto& image : inputs.images) {
            auto* output = typed->add_images();
            output->set_start(image.start);
            output->set_n_vit_h(image.n_vit_h);
            output->set_n_vit_w(image.n_vit_w);
            TensorPbConvert::torchToPb(output->mutable_patches(), image.patches);
            auto types = image.types.to(torch::kCPU).to(torch::kInt32).contiguous();
            for (int64_t index = 0; index < types.numel(); ++index) {
                output->add_types(types.data_ptr<int32_t>()[index]);
            }
            output->set_content_sha256(image.content_sha256);
            output->set_processor_identity(image.processor_identity);
        }
        return output_transport_->fetch(ip_port, request, server_context);
    }

private:
    static MMTransportConfig grpcOnlyTransportConfig() {
        MMTransportConfig config;
        config.mode = kMMTransportModeGrpc;
        return config;
    }

    std::unique_ptr<MMRemoteOutputTransport> output_transport_;
    MMTransportConfig                       transport_config_;
    int                                     device_id_;
};

}  // namespace rtp_llm
