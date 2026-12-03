#pragma once

#include <map>
#include <memory>
#include <optional>
#include <grpcpp/server_context.h>

#include <utility>
#include <vector>
#include <torch/python.h>
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalTypes.h"
#include "rtp_llm/cpp/embedding_engine/EmbeddingQuery.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/pybind/PyUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/ModelConfig.h"

namespace py = pybind11;

namespace grpc {
class ServerContext;
}

class MultimodalInputsPB;

namespace rtp_llm {

class DeferredMMRpc;

struct ExpandedOutput {
    torch::Tensor                               expanded_ids;
    torch::Tensor                               token_type_ids;
    torch::Tensor                               text_tokens_mask;
    torch::Tensor                               locs;
    std::shared_ptr<const MultimodalCacheSpans> cache_spans;
    ExpandedOutput(torch::Tensor                               expanded_ids     = {},
                   torch::Tensor                               token_type_ids   = {},
                   torch::Tensor                               text_tokens_mask = {},
                   torch::Tensor                               locs             = {},
                   std::shared_ptr<const MultimodalCacheSpans> cache_spans      = {}):
        expanded_ids(expanded_ids),
        token_type_ids(token_type_ids),
        text_tokens_mask(text_tokens_mask),
        locs(locs),
        cache_spans(std::move(cache_spans)) {}
};

class MultimodalProcessor {
public:
    MultimodalProcessor(py::object                   mm_process_engine,
                        const MMModelConfig&         mm_model_config,
                        int64_t                      max_seq_len,
                        kmonitor::MetricsReporterPtr metrics_reporter = nullptr):
        mm_process_engine_(mm_process_engine),
        metrics_reporter_(metrics_reporter),
        sep_token_ids_(mm_model_config.mm_sep_tokens),
        include_sep_tokens_(mm_model_config.include_sep_tokens),
        semantic_mm_token_id_(mm_model_config.semantic_mm_token_id),
        max_seq_len_(max_seq_len) {}

protected:
    py::object                   mm_process_engine_;
    kmonitor::MetricsReporterPtr metrics_reporter_ = nullptr;

    static std::string dashScopeMetadata(grpc::ServerContext* context, const char* key) {
        if (context == nullptr) {
            return "";
        }
        const auto& metadata = context->client_metadata();
        const auto  it       = metadata.find(key);
        return it == metadata.end() ? "" : std::string(it->second.data(), it->second.size());
    }

private:
    std::vector<std::vector<int64_t>> sep_token_ids_;
    bool                              include_sep_tokens_;
    int64_t                           semantic_mm_token_id_;
    int64_t                           max_seq_len_;

    virtual ErrorResult<MultimodalOutput> V41MultimodalEmbedding(const V41RequestInputs& inputs,
                                                                 const std::string&      ip_port,
                                                                 int64_t                 timeout_ms,
                                                                 int64_t                 request_id,
                                                                 grpc::ServerContext*    server_context);

    virtual ErrorResult<MultimodalOutput>
    MultimodalEmbedding(const std::vector<MultimodalInput>& mm_inputs,
                        const std::string&                  ip_port,
                        int64_t                             request_id,
                        grpc::ServerContext*                server_context,
                        std::optional<bool>                 input_inspection_enabled = std::nullopt) = 0;

    virtual ErrorResult<MultimodalOutput> MultimodalEmbeddingFromRpc(const MultimodalInputsPB& inputs,
                                                                     const std::string&        ip_port,
                                                                     int64_t                   request_id,
                                                                     grpc::ServerContext*      context,
                                                                     DeferredMMRpc*            deferred = nullptr);

    ErrorInfo setGenerateMultimodalFeatures(GenerateInput& input, MultimodalOutput& embedding);

    ErrorResult<ExpandedOutput>
    expandTokenIds(const std::vector<torch::Tensor>&                mm_embedding,
                   const torch::Tensor&                             token_ids,
                   torch::Tensor                                    token_type_ids = {},
                   const std::optional<std::vector<torch::Tensor>>& feature_hashes = std::nullopt);

    ErrorResult<ExpandedOutput>
    expandNativeVisionTokenIds(const GenerateInput&                             input,
                               const std::vector<torch::Tensor>&                features,
                               const std::optional<std::vector<torch::Tensor>>& feature_hashes,
                               const std::vector<torch::Tensor>&                layouts);

    static ErrorResult<std::map<int, int>> getNativeVisionLengths(const GenerateInput&              input,
                                                                  const std::vector<torch::Tensor>& features,
                                                                  const std::vector<torch::Tensor>& layouts);

    ErrorResult<std::vector<std::pair<int32_t, int32_t>>> getMultimodalTags(const torch::Tensor& token_ids);

    ErrorInfo checkExpandLength(const ExpandedOutput& expand_output);

    ErrorResult<ExpandedOutput>
    useExpandedTokenLayout(const GenerateInput&                             input,
                           const std::vector<torch::Tensor>&                features,
                           const std::optional<std::vector<torch::Tensor>>& feature_hashes,
                           const std::optional<std::vector<torch::Tensor>>& positions = std::nullopt);

public:
    virtual bool supportsDeferredPrefill() const {
        return false;
    }
    ErrorInfo preparePrefillLayout(GenerateInput& input);

    ErrorInfo updateMultimodalFeatures(std::shared_ptr<rtp_llm::GenerateInput>& input,
                                       grpc::ServerContext*                     server_context = nullptr);

    ErrorInfo updateMultimodalFeatures(GenerateInput& input);

    ErrorInfo updateMultimodalFeatures(GenerateInput&            input,
                                       const MultimodalInputsPB& mm_inputs,
                                       grpc::ServerContext*      server_context,
                                       DeferredMMRpc*            deferred = nullptr);

    ErrorInfo updateMultimodalFeatures(std::shared_ptr<rtp_llm::EmbeddingInput>&    input,
                                       const std::vector<rtp_llm::MultimodalInput>& mm_inputs,
                                       const std::string&                           vit_role_addr,
                                       grpc::ServerContext*                         server_context = nullptr);

    ErrorResult<MultimodalFeature> getMultimodalFeatures(const torch::Tensor&                         input_ids,
                                                         const std::vector<rtp_llm::MultimodalInput>& mm_inputs);
};

}  // namespace rtp_llm
