#pragma once

#include <unordered_map>
#include <vector>
#include <cstring>
#include <memory>
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"

namespace rtp_llm {
class QueryConverter {
public:
    static std::shared_ptr<GenerateInput> transQuery(const GenerateInputPB* input);

    static RequestInfo transRequestInfo(const RequestInfoPB& request_info_pb);

    static int resolveMaxNewTokens(const GenerateConfigPB& config_proto);

    static void transResponse(GenerateOutputsPB*     outputs,
                              const GenerateOutputs* response,
                              bool                   dump_aux_info,
                              const std::string&     aux_string,
                              const int32_t          eos_token_id);

    static std::vector<RoleAddr> getRoleAddrs(const GenerateConfigPB* config_proto);

    static torch::Tensor transTensor(const TensorPB& tensor_pb);

    static void transTensorPB(TensorPB* tensor_pb, const torch::Tensor& tensor);

    static constexpr size_t kBinaryTokenIdsThreshold = 1024;

    static torch::Tensor decodeTokenIds(const ::google::protobuf::RepeatedField<int32_t>& token_ids,
                                        const std::string&                                token_ids_bytes);

    static void encodeTokenIds(const int32_t*                              data,
                               size_t                                      num_tokens,
                               ::google::protobuf::RepeatedField<int32_t>* token_ids,
                               std::string*                                token_ids_bytes,
                               size_t                                      binary_threshold = kBinaryTokenIdsThreshold);

private:
    static std::shared_ptr<GenerateConfig> transGenerateConfig(const GenerateConfigPB* config_proto);

    template<typename Container, typename Accessor>
    static void
    stackBuffersToTensorPB(TensorPB* target_pb, const Container& source_container, Accessor tensor_accessor);

    template<typename T>
    static void
    mergeAndPadTensorsToTensorPB(TensorPB* target_pb, const std::vector<torch::Tensor>& tensors, T pad_value);

    // Logprob tensors are compact along dimension 0 and different outputs may
    // therefore have different row counts.  Pad only for protobuf transport;
    // logprobs_counts tells the client where to remove the transport padding.
    static void padAndStackLogprobTensorsToTensorPB(TensorPB* target_pb, const std::vector<torch::Tensor>& tensors);
};

}  // namespace rtp_llm
