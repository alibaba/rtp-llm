#include "rtp_llm/cpp/normal_engine/speculative/MtpDSparkCompute.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif
namespace rtp_llm {
namespace mtp {
namespace {
torch::Tensor toCudaInt32(const torch::Tensor& tensor, TensorHolder& host_holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }
    host_holder.hold_host(tensor);
    return tensor.to(torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA), /*non_blocking=*/true);
}

bool reduceDSparkCacheStoreStatus(bool local_ok, int tp_size, const torch::Stream& sync_stream, torch::Tensor& status) {
    if (tp_size <= 1) {
        return local_ok;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dspark_cache_store_tp_sync)");
    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(sync_stream));
    RTP_LLM_CHECK_WITH_INFO(status.defined(), "DSpARK cache-store TP status buffer is not initialized");
    status.fill_(local_ok ? 1 : 0);
    auto global_status = execAllReduce({status, ReduceOp::Min, false, ParallelMode::TP}).buffer;
    return global_status.item<int32_t>() != 0;
}

}  // namespace
void prepareDSparkProposeInput(GptModelInputs&            draft_input,
                               const DSparkRoundState&    round_state,
                               size_t                     propose_step,
                               int32_t                    mask_token_id,
                               bool                       sample_from_anchor,
                               DSparkProposeInputBuffers& buffers,
                               TensorHolder&              host_holder) {
    const auto& anchors        = round_state.anchors;
    const auto& committed_ends = round_state.committed_ends;
    RTP_LLM_CHECK_WITH_INFO(anchors.defined() && anchors.dim() == 1, "dspark propose anchors must be a 1-D tensor");
    RTP_LLM_CHECK_WITH_INFO(committed_ends.defined() && committed_ends.numel() == anchors.numel(),
                            "dspark propose committed ends must contain one value per anchor");
    RTP_LLM_CHECK_WITH_INFO(propose_step > 0, "dspark draft width must be positive");
    RTP_LLM_CHECK_WITH_INFO(mask_token_id >= 0, "dspark requires a non-negative noise token id, got %d", mask_token_id);

    const int64_t batch_size    = anchors.numel();
    const int64_t query_width   = static_cast<int64_t>(propose_step) + static_cast<int64_t>(!sample_from_anchor);
    const int64_t logits_rows   = batch_size * static_cast<int64_t>(propose_step);
    const auto    cuda_i32      = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const bool    width_changed = buffers.query_width != query_width;
    if (round_state.proposal_tokens.defined()) {
        const auto& tokens = round_state.proposal_tokens;
        RTP_LLM_CHECK_WITH_INFO(tokens.is_cuda() && tokens.scalar_type() == torch::kInt32 && tokens.dim() == 1
                                    && tokens.numel() == batch_size * query_width && tokens.is_contiguous(),
                                "dspark fused proposal tokens must be contiguous CUDA int32 [batch * width]");
        draft_input.combo_tokens = tokens;
    } else {
        if (!buffers.combo_tokens.defined() || buffers.combo_tokens.dim() != 2
            || buffers.combo_tokens.size(1) != query_width || buffers.combo_tokens.size(0) < batch_size) {
            buffers.combo_tokens = torch::full({batch_size, query_width}, mask_token_id, cuda_i32);
        }
        auto combo_tokens = buffers.combo_tokens.narrow(0, 0, batch_size);
        combo_tokens.select(1, 0).copy_(toCudaInt32(anchors, host_holder));
        draft_input.combo_tokens = combo_tokens.reshape({-1});
    }
    if (!buffers.input_lengths.defined() || width_changed || buffers.input_lengths.size(0) < batch_size) {
        buffers.input_lengths = torch::full({batch_size}, query_width, cuda_i32);
    }
    if (!buffers.lm_output_indexes.defined() || width_changed || buffers.lm_output_indexes.numel() < logits_rows) {
        if (sample_from_anchor) {
            buffers.lm_output_indexes = torch::arange(logits_rows, cuda_i32);
        } else {
            buffers.lm_output_indexes = torch::arange(batch_size * query_width, cuda_i32)
                                            .view({batch_size, query_width})
                                            .narrow(1, 1, propose_step)
                                            .contiguous()
                                            .view({-1});
        }
    }

    buffers.query_width = query_width;
    draft_input.combo_position_ids =
        expandDSparkPositionIds(toCudaInt32(round_state.position_bases, host_holder), query_width);
    draft_input.last_hidden_states      = torch::Tensor();
    draft_input.prefix_lengths          = toCudaInt32(committed_ends, host_holder).contiguous();
    draft_input.input_lengths           = buffers.input_lengths.narrow(0, 0, batch_size);
    draft_input.sequence_lengths        = torch::empty({0}, cuda_i32);
    draft_input.sequence_lengths_plus_1 = torch::Tensor();
    draft_input.lm_output_indexes       = buffers.lm_output_indexes.narrow(0, 0, logits_rows);
    /** This flag selects multi-token CUDA graph geometry; forward_propose selects the model phase. */
    draft_input.is_target_verify = true;
}

torch::Tensor expandDSparkPositionIds(const torch::Tensor& position_bases, int64_t width) {
    if (!position_bases.defined() || position_bases.numel() == 0) {
        return {};
    }
    RTP_LLM_CHECK_WITH_INFO(width > 0, "DSpARK position width must be positive, got %ld", width);
    RTP_LLM_CHECK_WITH_INFO(
        position_bases.dim() == 2, "DSpARK position bases must be [batch, factor], got dim=%ld", position_bases.dim());
#if USING_CUDA
    if (position_bases.is_cuda() && position_bases.scalar_type() == torch::kInt32 && position_bases.stride(1) == 1
        && position_bases.get_device() == at::cuda::current_device()) {
        auto result = torch::empty({position_bases.numel() * width}, position_bases.options());
        c10::cuda::CUDACachingAllocator::recordStream(position_bases.storage().data_ptr(),
                                                      cuda_graph::graphGetCurrentStream());
        invokeMtpPositionExpand(position_bases, result, width, at::cuda::getCurrentCUDAStream().stream());
        return result;
    }
#endif
    auto bases = position_bases.to(torch::kInt32).unsqueeze(1);
    auto steps =
        torch::arange(width, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA)).reshape({1, width, 1});
    return (bases + steps).reshape({-1}).contiguous();
}

DSparkCacheStoreDrainGuard::~DSparkCacheStoreDrainGuard() {
    if (!armed) {
        return;
    }
    auto drain = [](ModelBase* model, const char* name) {
        if (model == nullptr) {
            return;
        }
        try {
            const auto error = model->waitCacheStorePublication();
            if (!error.empty()) {
                RTP_LLM_LOG_ERROR(
                    "DSpARK local %s publication drain cannot prove KV safety; stopping: %s", name, error.c_str());
                std::terminate();
            }
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("DSpARK local %s publication drain threw; stopping before KV reuse: %s", name, e.what());
            std::terminate();
        } catch (...) {
            RTP_LLM_LOG_ERROR("DSpARK local %s publication drain threw; stopping before KV reuse", name);
            std::terminate();
        }
    };
    drain(target, "target");
    drain(draft, "draft");
}

std::string finishDSparkCachePublication(ModelBase*                       target,
                                         ModelBase*                       draft,
                                         const ParallelismConfig&         parallelism_config,
                                         const torch::Stream&             sync_stream,
                                         torch::Tensor&                   status,
                                         const std::function<bool(bool)>& reduce_status) {
    const int tp_rank              = parallelism_config.tp_rank;
    auto      wait_for_publication = [tp_rank](ModelBase* model, const char* role) {
        if (model == nullptr) {
            return std::string(role) + " cache-store publication model is unavailable";
        }
        try {
            return model->waitCacheStorePublication();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR(
                "DSpARK %s cache-store publication wait threw on TP rank %d: %s", role, tp_rank, e.what());
            return std::string("wait threw: ") + e.what();
        } catch (...) {
            RTP_LLM_LOG_ERROR(
                "DSpARK %s cache-store publication wait threw on TP rank %d: unknown exception", role, tp_rank);
            return std::string("wait threw an unknown exception");
        }
    };

    /** Both waits must finish before every TP rank enters the status reduction. */
    const std::string target_error = wait_for_publication(target, "target");
    const std::string draft_error  = wait_for_publication(draft, "draft");
    const bool        local_ok     = target_error.empty() && draft_error.empty();
    if (!local_ok) {
        RTP_LLM_LOG_ERROR("DSpARK cache-store publication failed on TP rank %d: target=[%s], draft=[%s]",
                          tp_rank,
                          target_error.c_str(),
                          draft_error.c_str());
    }

    const bool global_ok = reduce_status ?
                               reduce_status(local_ok) :
                               reduceDSparkCacheStoreStatus(local_ok, parallelism_config.tp_size, sync_stream, status);
    if (global_ok) {
        return {};
    }
    std::string error = "DSpARK cache-store publication failed before decode dispatch";
    if (!target_error.empty()) {
        error += "; target: " + target_error;
    }
    if (!draft_error.empty()) {
        error += "; draft: " + draft_error;
    }
    return error;
}

}  // namespace mtp
}  // namespace rtp_llm
