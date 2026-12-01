#pragma once

#include "rtp_llm/cpp/model_rpc/LocalRpcServer.h"
#include "rtp_llm/cpp/model_rpc/RPCPool.h"
#include "rtp_llm/cpp/model_rpc/proto/mock_engine.grpc.pb.h"

namespace rtp_llm {

// The experimental Prefill worker runs the native scheduler and hands the
// remaining tokens to a Java Mock Decode worker. No GPU KV data is transferred.
class MockPrefillRpcServer final: public LocalRpcServer {
public:
    grpc::Status GenerateStreamCall(grpc::ServerContext*                   context,
                                    const GenerateInputPB*                 request,
                                    grpc::ServerWriter<GenerateOutputsPB>* writer) override;

private:
    Pool<flexlb::mock::engine::MockDecodeService> decode_connections_;
};

}  // namespace rtp_llm
