#include "rtp_llm/cpp/model_rpc/MockPrefillRpcServer.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>

#include "rtp_llm/cpp/model_rpc/RpcTimeoutUtils.h"
#include "rtp_llm/cpp/utils/AtomicUtil.h"
#include "rtp_llm/cpp/utils/GrpcAddressUtil.h"

namespace rtp_llm {
namespace {

using flexlb::mock::engine::DecodeFrame;
using flexlb::mock::engine::DecodeLayout;
using flexlb::mock::engine::MockDecodePromptPB;
using flexlb::mock::engine::RemoteStage;

// GenerateResponseStream.MAX_FRAME_TOKENS in the Java Mock Decode protocol.
constexpr int32_t kMaxDecodeFrameTokens = 4096;

int32_t remainingTimeoutMs(std::chrono::system_clock::time_point deadline) {
    return clampRpcTimeoutMsToInt32(std::max<int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::system_clock::now()).count()));
}

class FirstTokenWriter final: public LocalRpcServer::WriterInterface {
public:
    bool Write(const GenerateOutputsPB& message, grpc::WriteOptions) override {
        if (received) {
            return false;
        }
        output   = message;
        received = true;
        return true;
    }

    GenerateOutputsPB output;
    bool              received = false;
};

// Match PromptCacheKeys.roll, including Java's sign-extending right shift.
void fillDecodePrompt(const GenerateInputPB& request, const DecodeLayout& layout, MockDecodePromptPB& prompt) {
    const int block_size = layout.block_size();
    prompt.set_input_length(request.token_ids_size());
    prompt.set_block_size(block_size);
    uint64_t  hash            = layout.cache_key_seed();
    const int complete_tokens = request.token_ids_size() - request.token_ids_size() % block_size;
    for (int i = 0; i < complete_tokens; ++i) {
        const uint64_t upper = (hash >> 32) | ((hash >> 63) ? 0xffffffff00000000ULL : 0ULL);
        hash ^= static_cast<uint64_t>(request.token_ids(i)) + 0x9e3779b97f4a7c15ULL + (hash << 12) + upper;
        if ((i + 1) % block_size == 0) {
            prompt.add_block_keys(hash);
        }
    }
}

DecodeFrame makeFrame(const GenerateInputPB& request, RemoteStage stage) {
    DecodeFrame frame;
    frame.set_stage(stage);
    frame.set_request_id(request.request_id());
    // The request ID is preserved across the stream. The client ID is also
    // required by the Decode Mock's allocation identity.
    frame.set_client_id(request.client_id().empty() ? "native-prefill-mock" : request.client_id());
    return frame;
}

void attachPrefillAux(AuxInfoPB& aux, const AuxInfoPB& prefill) {
    aux.set_decode_total_reuse_len(aux.total_reuse_len());
    aux.set_decode_local_reuse_len(aux.local_reuse_len());
    aux.set_decode_remote_reuse_len(aux.remote_reuse_len());
    aux.set_prefill_total_reuse_len(prefill.total_reuse_len());
    aux.set_prefill_local_reuse_len(prefill.local_reuse_len());
    aux.set_total_reuse_len(prefill.total_reuse_len());
    aux.set_local_reuse_len(prefill.local_reuse_len());
    aux.set_prefix_len(prefill.prefix_len());
    aux.clear_remote_reuse_len();
    aux.set_first_token_cost_time_us(prefill.first_token_cost_time_us());
    aux.set_pd_sep(true);
}

}  // namespace

grpc::Status MockPrefillRpcServer::GenerateStreamCall(grpc::ServerContext*                   context,
                                                      const GenerateInputPB*                 request,
                                                      grpc::ServerWriter<GenerateOutputsPB>* writer) {
    if (request == nullptr || request->generate_config().max_new_tokens() <= 1) {
        return LocalRpcServer::GenerateStreamCall(context, request, writer);
    }
    const auto& config = request->generate_config();
    if (!context || !writer || !config.can_use_pd_separation() || config.prefill_only()
        || config.num_return_sequences() > 1 || config.num_beams() > 1 || !config.variable_num_beams().empty()
        || config.return_logprobs() || request->token_ids().empty() || !request->multimodal_inputs().empty()
        || request->has_v41_inputs() || request->has_multimodal_token_layout()) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "Native Mock PD requires text, one sequence, and a Decode route");
    }
    std::string address;
    for (const auto& target : config.role_addrs()) {
        if (target.role() != RoleAddrPB::DECODE) {
            continue;
        }
        const auto endpoint = formatGrpcHostPort(target.ip(), target.grpc_port());
        if (endpoint.empty() || !address.empty()) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Native Mock PD requires one valid Decode route");
        }
        address = endpoint;
    }
    if (address.empty()) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Missing Mock Decode route");
    }

    AtomicGuard request_guard(onflight_requests_);
    const auto  deadline   = std::min(context->deadline(),
                                   std::chrono::system_clock::now()
                                       + std::chrono::milliseconds(normalizeRpcTimeoutMs(
                                           config.timeout_ms(), maga_init_params_.pd_sep_config.max_rpc_timeout_ms)));
    auto        connection = decode_connections_.getConnection(address);
    if (!connection.ok()) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Could not connect to Mock Decode");
    }
    // Propagate client cancellation to the outstanding Decode allocation.
    auto layout_context = grpc::ClientContext::FromServerContext(*context);
    layout_context->set_deadline(deadline);
    DecodeLayout layout;
    auto         status = connection->stub->GetDecodeLayout(layout_context.get(), EmptyPB{}, &layout);
    if (!status.ok()) {
        return status;
    }
    if (layout.block_size() <= 0) {
        return grpc::Status(grpc::StatusCode::DATA_LOSS, "Invalid Mock Decode block size");
    }

    auto decode_context = grpc::ClientContext::FromServerContext(*context);
    decode_context->set_deadline(deadline);
    auto remote = connection->stub->RemoteGenerate(decode_context.get());
    // A short read/write must surface the peer's actual error when available.
    auto finish_incomplete = [&] {
        remote->WritesDone();
        auto result = remote->Finish();
        return result.ok() ? grpc::Status(grpc::StatusCode::DATA_LOSS, "Incomplete Mock Decode stream") : result;
    };
    auto  allocate = makeFrame(*request, RemoteStage::ALLOCATE);
    auto& input    = *allocate.mutable_input();
    input.CopyFrom(*request);
    input.clear_token_ids();
    input.clear_group_id();
    input.clear_group_size();
    input.mutable_generate_config()->clear_group_timeout();
    input.mutable_generate_config()->set_timeout_ms(remainingTimeoutMs(deadline));
    fillDecodePrompt(*request, layout, *allocate.mutable_prompt());

    GenerateOutputsPB ack;
    if (!remote->Write(allocate) || !remote->Read(&ack)) {
        return finish_incomplete();
    }
    if (ack.has_flatten_output() || (ack.has_error_info() && ack.error_info().error_code() != 0)) {
        decode_context->TryCancel();
        remote->Finish();
        return grpc::Status(grpc::StatusCode::DATA_LOSS, "Invalid Mock Decode allocation acknowledgement");
    }

    GenerateInputPB local_input(*request);
    auto*           local_config = local_input.mutable_generate_config();
    local_config->set_max_new_tokens(1);
    local_config->set_min_new_tokens(0);
    local_config->set_ignore_eos(true);
    local_config->set_timeout_ms(remainingTimeoutMs(deadline));
    FirstTokenWriter first;
    status              = generateLocalStream(context, &local_input, &first, nullptr);
    const auto& flatten = first.output.flatten_output();
    if (!status.ok() || !first.received || flatten.aux_info_size() != 1 || flatten.finished_size() != 1
        || !flatten.finished(0) || flatten.output_ids().int32_data().size() != sizeof(int32_t)) {
        decode_context->TryCancel();
        remote->Finish();
        return status.ok() ? grpc::Status(grpc::StatusCode::DATA_LOSS, "Missing native Mock Prefill token") : status;
    }

    if (!remote->Write(makeFrame(*request, RemoteStage::LOAD))) {
        return finish_incomplete();
    }
    const auto first_token_bytes = flatten.output_ids().int32_data();
    int32_t    first_token;
    std::memcpy(&first_token, first_token_bytes.data(), sizeof(first_token));
    const AuxInfoPB prefill_aux  = flatten.aux_info(0);
    auto*           first_output = first.output.mutable_flatten_output();
    first_output->set_finished(0, false);
    first_output->mutable_aux_info(0)->set_pd_sep(true);
    first_output->mutable_aux_info(0)->set_prefill_total_reuse_len(prefill_aux.total_reuse_len());
    first_output->mutable_aux_info(0)->set_prefill_local_reuse_len(prefill_aux.local_reuse_len());
    if (!writer->Write(first.output)) {
        decode_context->TryCancel();
        remote->Finish();
        return grpc::Status(grpc::StatusCode::CANCELLED, "Mock Prefill response stream closed");
    }

    ack.Clear();
    if (!remote->Read(&ack)) {
        return finish_incomplete();
    }
    if (ack.request_id() != request->request_id() || !ack.has_error_info() || ack.error_info().error_code() != 0) {
        decode_context->TryCancel();
        remote->Finish();
        return grpc::Status(grpc::StatusCode::DATA_LOSS, "Invalid Mock Decode load acknowledgement");
    }
    auto generate = makeFrame(*request, RemoteStage::GENERATE);
    generate.set_first_generate_token_id(first_token);
    generate.set_computed_kv_end(request->token_ids_size());
    if (!remote->Write(generate)) {
        return finish_incomplete();
    }
    remote->WritesDone();

    bool              finished  = false;
    int32_t           generated = 1;
    GenerateOutputsPB output;
    while (remote->Read(&output)) {
        const auto& frame = output.flatten_output();
        if (finished || output.request_id() != request->request_id() || !output.has_flatten_output()
            || frame.finished_size() != 1 || frame.aux_info_size() != 1 || frame.has_output_ids()) {
            decode_context->TryCancel();
            remote->Finish();
            return grpc::Status(grpc::StatusCode::DATA_LOSS, "Invalid Mock Decode output");
        }
        auto&         aux   = *output.mutable_flatten_output()->mutable_aux_info(0);
        const int32_t width = aux.step_output_len();
        if (width < 0 || width > kMaxDecodeFrameTokens || aux.output_len() > config.max_new_tokens()
            || static_cast<int64_t>(aux.output_len()) - generated != width || (width == 0 && !frame.finished(0))) {
            decode_context->TryCancel();
            remote->Finish();
            return grpc::Status(grpc::StatusCode::DATA_LOSS, "Invalid Mock Decode token count");
        }
        // The internal Decode stream sends lengths. The public RTP stream expects
        // the token IDs for each step, as in the Java Mock Prefill relay.
        auto& ids = *output.mutable_flatten_output()->mutable_output_ids();
        ids.set_data_type(TensorPB::INT32);
        ids.add_shape(1);
        ids.add_shape(1);
        ids.add_shape(width);
        auto& bytes = *ids.mutable_int32_data();
        bytes.resize(width * sizeof(first_token));
        for (int32_t i = 0; i < width; ++i) {
            std::memcpy(bytes.data() + i * sizeof(first_token), first_token_bytes.data(), sizeof(first_token));
        }
        attachPrefillAux(aux, prefill_aux);
        if (!writer->Write(output)) {
            decode_context->TryCancel();
            remote->Finish();
            return grpc::Status(grpc::StatusCode::CANCELLED, "Mock Decode response stream closed");
        }
        generated = aux.output_len();
        finished  = frame.finished(0);
    }
    status = remote->Finish();
    return status.ok() && !finished ?
               grpc::Status(grpc::StatusCode::DATA_LOSS, "Mock Decode ended without a final output") :
               status;
}

}  // namespace rtp_llm
