#include "ATen/ops/ones.h"
#include "c10/core/ScalarType.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include "rtp_llm/cpp/embedding_engine/EmbeddingExecutor.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/pybind/PyUtils.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include <ATen/TensorIndexing.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <new>
#include "rtp_llm/cpp/utils/DebugUtils.h"
using namespace std;
using namespace at::indexing;

namespace rtp_llm {

namespace HandlerArgs {

static const char* names[] = {
    "input_lengths",
    "hidden_states",
    "input_ids",
    "attention_mask",
    "moe_gating",
};
static_assert(sizeof(names) / sizeof(names[0]) <= NUM_INPUT_TYPES, "redundant handler arg name");
static_assert(sizeof(names) / sizeof(names[0]) >= NUM_INPUT_TYPES, "missing handler arg name");

static bool set_by_str(Flag& flag, const char* name) {
    for (size_t i = 0; i < NUM_INPUT_TYPES; ++i) {
        if (std::strcmp(names[i], name) == 0) {
            flag.set(i);
            return true;
        }
    }
    return false;
}

static const char* get_name(Arg idx) {
    return names[static_cast<size_t>(idx)];
}

static bool has_arg(const Flag& flag, Arg idx) {
    return flag.test(static_cast<size_t>(idx));
}

}  // namespace HandlerArgs

EmbeddingExecutor::EmbeddingExecutor(const EngineInitParams& params, py::object handler):
    handler_(handler),
    handler_args_(),
    metrics_reporter_(params.metrics_reporter),
    model_config_(params.model_config_),
    parallelism_config(params.parallelism_config),
    eplb_config(params.eplb_config) {
    GptModelInitParams model_init_params({
        params.gpt_weights,
        Executor::genModelDescription(model_config_, parallelism_config, eplb_config, params.moe_config),
        nullopt,  // no kv cache buffer for embedding executor
        0,
        parallelism_config,
    });
    model_init_params.metrics_reporter = metrics_reporter_;

    RTP_LLM_CHECK_WITH_INFO(!params.py_model.is_none(), "py_model must be provided, legacy C++ GptModel path removed");
    RTP_LLM_LOG_INFO("init executor with python model");
    // Model-input dumps target autoregressive Normal/MTP replay. Embedding and
    // rerank use a different input contract and intentionally do not need it.
    auto model = std::make_unique<PyWrappedModel>(model_init_params, params.py_model, true);

    init_position_ids(model_config_.max_seq_len);
    std::vector<std::string> handler_args;
    {
        py::gil_scoped_acquire acquire;
        pooled_output_ = model->usePooledEmbeddingForward(handler_);
        if (pooled_output_) {
            RTP_LLM_LOG_INFO("embedding executor enabled pooled token rows for scoring");
        }
        device_output_handler_ = py::hasattr(handler_, "extend_forward_on_device");
        requires_host_input_metadata_ =
            py::getattr(params.py_model, "requires_host_input_metadata", py::bool_(false)).cast<bool>();
        torch_type_  = py::module::import("torch").attr("Tensor");
        handler_args = py::cast<std::vector<std::string>>(handler_.attr("extend_forward_args")());
    }

    model_ = std::move(model);
    for (const auto& name : handler_args) {
        if (!HandlerArgs::set_by_str(handler_args_, name.c_str())) {
            RTP_LLM_LOG_WARNING("unknown handler arg: \"%s\", ignored", name.c_str());
        }
    }
}

void EmbeddingExecutor::init_position_ids(int max_seq_len) {
    max_position_ids_tensor_ = torch::arange(max_seq_len, torch::kInt32);
}

namespace {
// Only the staging allocation is optional. Copy, stream and device failures
// must still reach the request's normal error handling.
torch::Tensor emptyPinnedHostOrPageable(at::IntArrayRef sizes, const torch::TensorOptions& options, bool& use_pinned) {
    if (use_pinned) {
        try {
            return torch::empty(sizes, options.pinned_memory(true));
        } catch (const std::exception& ex) {
            if (!isTorchCudaOom(ex) && dynamic_cast<const std::bad_alloc*>(&ex) == nullptr) {
                throw;
            }
            use_pinned = false;
        }
    }
    return torch::empty(sizes, options.pinned_memory(false));
}

#if USING_CUDA
torch::Tensor toCudaInt32ModelInput(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return tensor;
    }
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), options);
    }
    return tensor.to(options, /*non_blocking=*/true);
}
#endif
}  // namespace

absl::StatusOr<GptModelInputs> EmbeddingExecutor::gatherModelInput(const std::list<EmbeddingStreamPtr>& streams) const {
    int64_t token_num  = 0;
    int64_t batch_size = 0;
    calcTokenNum(streams, token_num, batch_size);
    GptModelInputs model_input;
    bool           use_pinned = true;
    const auto     host_i32   = [&use_pinned](at::IntArrayRef sizes) {
        return emptyPinnedHostOrPageable(sizes, torch::TensorOptions(torch::kInt32).device(torch::kCPU), use_pinned);
    };

    torch::Tensor packed_fields;
    if (pooled_output_ && requires_host_input_metadata_) {
        // Keep the host fields available to the encoder's planner while making
        // its device token, position, type and optional mask one DMA transfer.
        const bool has_media = std::any_of(
            streams.begin(), streams.end(), [](const auto& stream) { return stream->multimodalFeature().has_value(); });
        packed_fields                     = host_i32({has_media ? 4 : 3, token_num});
        model_input.combo_tokens          = packed_fields[0];
        model_input.combo_position_ids    = packed_fields[1];
        model_input.combo_tokens_type_ids = packed_fields[2];
    } else {
        model_input.combo_tokens          = host_i32({token_num});
        model_input.combo_position_ids    = host_i32({token_num});
        model_input.combo_tokens_type_ids = host_i32({token_num});
    }
    model_input.input_lengths    = host_i32({batch_size});
    model_input.sequence_lengths = host_i32({0});
    model_input.prefix_lengths   = host_i32({batch_size}).zero_();
    int* merged_tokens           = model_input.combo_tokens.data_ptr<int>();
    int* input_lengths           = model_input.input_lengths.data_ptr<int>();
    int* merged_positon_ids      = model_input.combo_position_ids.data_ptr<int>();
    int* merged_token_type_ids   = model_input.combo_tokens_type_ids.data_ptr<int>();
    int  token_idx               = 0;
    int  batch_idx               = 0;
    int  position_bias           = 0;
    if (model_config_.position_ids_style == 1) {
        position_bias = model_config_.special_tokens.pad_token_id + 1;
    }

    std::vector<torch::Tensor> gathered_mm_features;
    std::vector<int>           new_locs;
    torch::Tensor              merged_text_mask;
    std::vector<torch::Tensor> gathered_input_embeddings;
    std::vector<int>           gathered_input_embeddings_locs;
    for (auto& stream : streams) {
        int         length     = stream->inputLength();
        int         batchSize  = stream->batchSize();
        const auto& mm_feature = stream->multimodalFeature();
        if (mm_feature.has_value()) {
            for (const auto& feature : mm_feature.value().features) {
                gathered_mm_features.emplace_back(feature);
            }
            const auto& feature = mm_feature.value();
            if (!feature.locs.defined() || !feature.locs.device().is_cpu()
                || feature.locs.scalar_type() != torch::kInt32 || !feature.text_tokens_mask.defined()
                || !feature.text_tokens_mask.device().is_cpu()
                || feature.text_tokens_mask.scalar_type() != torch::kInt32) {
                return absl::InvalidArgumentError("multimodal locs and text_tokens_mask must be CPU int32 tensors");
            }
            const auto mm_locs      = feature.locs.contiguous();
            auto       mm_locs_data = mm_locs.data_ptr<int>();
            for (int i = 0; i < mm_locs.numel(); ++i) {
                new_locs.push_back(mm_locs_data[i] + token_idx);
            }
            const auto text_token_mask = feature.text_tokens_mask.contiguous();
            if (text_token_mask.numel() != length) {
                return absl::InvalidArgumentError("text_tokens_mask length does not match input length");
            }
            if (!merged_text_mask.defined()) {
                // Fill preceding text-only streams before appending this mask.
                merged_text_mask = packed_fields.defined() ? packed_fields[3] : host_i32({token_num});
                std::fill_n(merged_text_mask.data_ptr<int>(), token_idx, 1);
            }
            memcpy(merged_text_mask.data_ptr<int>() + token_idx,
                   text_token_mask.data_ptr<int>(),
                   text_token_mask.numel() * sizeof(int));
        } else if (merged_text_mask.defined()) {
            std::fill_n(merged_text_mask.data_ptr<int>() + token_idx, length, 1);
        }

        if (stream->embeddingInput()->input_embeddings.has_value()) {
            gathered_input_embeddings.emplace_back(stream->embeddingInput()->input_embeddings.value().cpu());
            gathered_input_embeddings_locs.push_back(token_idx);
        }
        memcpy(
            merged_tokens + (int)token_idx, stream->embeddingInput()->token_ids.data_ptr(), length * sizeof(int32_t));
        memcpy(merged_token_type_ids + (int)token_idx,
               stream->embeddingInput()->token_type_ids.data_ptr(),
               length * sizeof(int32_t));
        memcpy(input_lengths + (int)batch_idx,
               stream->embeddingInput()->input_lengths.data_ptr(),
               stream->batchSize() * sizeof(int32_t));
        int length_idx = 0;
        for (int i = 0; i < batchSize; i++) {
            int seqLen = stream->embeddingInput()->input_lengths.data_ptr<int32_t>()[i];
            RTP_LLM_CHECK_WITH_INFO(seqLen + position_bias <= (int)max_position_ids_tensor_.size(0),
                                    "seqlen(%d) + position_bias(%d) exceed max_position_length(%d)",
                                    int(seqLen),
                                    int(position_bias),
                                    (int)max_position_ids_tensor_.size(0));
            memcpy(merged_positon_ids + token_idx + length_idx,
                   max_position_ids_tensor_.data_ptr<int32_t>() + position_bias,
                   seqLen * sizeof(int32_t));
            length_idx += seqLen;
        }

        if (length_idx != length) {
            return absl::InternalError("stream total_length not equal to sum of lengths");
        }
        batch_idx += stream->batchSize();
        token_idx += length;
    }
    if (!gathered_mm_features.empty()) {
        model_input.multimodal_features = std::move(gathered_mm_features);
        model_input.mm_features_locs =
            torch::from_blob(new_locs.data(), {(int64_t)new_locs.size()}, torch::kInt32).clone();
        model_input.text_tokens_mask = std::move(merged_text_mask);
    }

    if (!gathered_input_embeddings.empty()) {
        model_input.input_embeddings      = std::move(gathered_input_embeddings);
        model_input.input_embeddings_locs = torch::from_blob(gathered_input_embeddings_locs.data(),
                                                             {(int64_t)gathered_input_embeddings_locs.size()},
                                                             torch::kInt32)
                                                .clone();
    }

    size_t max_seq_len = *std::max_element(input_lengths, input_lengths + batch_size);
    if (HandlerArgs::has_arg(handler_args_, HandlerArgs::Arg::MOE_GATING)) {
        model_input.need_moe_gating = true;
    }
    reportMetrics(batch_size, token_num, max_seq_len);
#if USING_CUDA || USING_ROCM
    if (!use_pinned && !model_input.combo_position_ids.is_pinned()) {
        // The shared attention path otherwise sends host position IDs to its
        // pinned-only fused copier. Upload this pageable view synchronously.
        model_input.combo_position_ids = model_input.combo_position_ids.to(torch::kCUDA);
    }
#endif
#if USING_CUDA
    // TODO(async): embedding streams are still gathered through CPU pointers,
    // but the model-facing GptModelInputs metadata should be CUDA resident.
    // Non-CUDA platforms keep the host pipeline: buildPyAttentionInputs's
    // device-metadata branch requires the CUDA-only metadata kernel.
    // Models that prepare attention from host tokens reuse the pinned inputs;
    // PyWrappedModel also supplies device IDs for embedding lookup.
    if (!requires_host_input_metadata_) {
        model_input.combo_tokens     = toCudaInt32ModelInput(model_input.combo_tokens);
        model_input.input_lengths    = toCudaInt32ModelInput(model_input.input_lengths);
        model_input.sequence_lengths = toCudaInt32ModelInput(model_input.sequence_lengths);
        model_input.prefix_lengths   = toCudaInt32ModelInput(model_input.prefix_lengths);
    }
#endif
    return model_input;
}

ModelRequest EmbeddingExecutor::generateOldModelRequest(GptModelInputs& model_input) {
    // Python handlers (extend_forward) expect these metadata tensors on CPU,
    // while gatherModelInput now keeps the model-facing copies CUDA resident.
    auto to_cpu = [](const torch::Tensor& tensor) {
        return tensor.defined() && tensor.is_cuda() ? tensor.cpu() : tensor;
    };
    ModelRequest model_request;
    model_request.generate_batch_size = 0;
    model_request.context_batch_size  = model_input.input_lengths.size(0);
    if (pooled_output_) {
        // The compact scorer consumes only the encoder output.
        return model_request;
    }
    model_request.combo_tokens         = to_cpu(model_input.combo_tokens);
    model_request.combo_position_ids   = to_cpu(model_input.combo_position_ids);
    model_request.combo_token_type_ids = to_cpu(model_input.combo_tokens_type_ids);
    model_request.input_lengths        = to_cpu(model_input.input_lengths);
    model_request.sequence_lengths     = to_cpu(model_input.sequence_lengths);
    model_request.prefix_lengths       = to_cpu(model_input.prefix_lengths);
    model_request.attention_mask       = model_input.attention_mask;
    return model_request;
}

void EmbeddingExecutor::calcTokenNum(const list<EmbeddingStreamPtr>& streams,
                                     int64_t&                        token_num,
                                     int64_t&                        batch_size) const {
    token_num  = 0;
    batch_size = 0;
    for (auto& stream : streams) {
        token_num += stream->inputLength();
        batch_size += stream->batchSize();
    }
}

unique_ptr<GptModelOutputs> EmbeddingExecutor::copyResultToCPU(th::Tensor gpu_outputs) const {
    auto output           = std::make_unique<GptModelOutputs>();
    output->hidden_states = gpu_outputs.cpu();
    return output;
}

absl::Status EmbeddingExecutor::sliceTensor(py::object                           tensor,
                                            const std::list<EmbeddingStreamPtr>& streams,
                                            int                                  total_batch_size,
                                            bool                                 overlap) {
    auto gpu_tensors = py::cast<torch::Tensor>(tensor);
    if (total_batch_size != gpu_tensors.size(0)) {
        std::ostringstream error_msg;
        error_msg << "total batch size not equal to output tensor at dim 0: " << total_batch_size << " vs "
                  << gpu_tensors.size(0);
        return absl::InternalError(error_msg.str());
    }
    torch::Tensor               cpu_tensors;
    std::shared_ptr<c10::Event> ready;
    bool                        use_pinned = true;
    if (overlap && gpu_tensors.is_cuda()
        && gpu_tensors.get_device() == parallelism_config.world_rank % parallelism_config.local_world_size) {
        cpu_tensors =
            emptyPinnedHostOrPageable(gpu_tensors.sizes(), gpu_tensors.options().device(torch::kCPU), use_pinned);
        if (use_pinned) {
            // A handler can return storage allocated on a different stream. Keep the
            // allocator from reusing it while this stream's D2H is still in flight.
            const c10::impl::VirtualGuardImpl guard(gpu_tensors.device().type());
            gpu_tensors.record_stream(guard.getStream(gpu_tensors.device()));
            cpu_tensors.copy_(gpu_tensors, /*non_blocking=*/true);
            ready = runtimeTryCreateEvent();
        }
    }
    if (ready) {
        oldest_result_   = std::move(previous_result_);
        previous_result_ = ready;
    } else {
        // CPU results need not depend on all queued model work. Finish its reads
        // before notifying the caller or rotating TensorHolder's staging buffers.
        py::gil_scoped_release release;
        if (!cpu_tensors.defined()) {
            cpu_tensors = gpu_tensors.cpu();
        } else if (!use_pinned) {
            cpu_tensors.copy_(gpu_tensors, /*non_blocking=*/false);
        }
        cudaSyncAndCheck();
    }
    int index = 0;
    for (auto& stream : streams) {
        if (index + stream->batchSize() > cpu_tensors.size(0)) {
            std::ostringstream error_msg;
            error_msg << "current index exceed output tensor at dim 0: " << index << ":" << index + stream->batchSize()
                      << "tensor size: " << cpu_tensors.size(0);
            return absl::InternalError(error_msg.str());
        }
        torch::Tensor sliced_tensor = cpu_tensors.slice(0, index, index + stream->batchSize(), 1);
        stream->updateTensorOutput(sliced_tensor, ready);
        index += stream->batchSize();
    }
    return absl::OkStatus();
}

absl::Status EmbeddingExecutor::slicePyList(py::object                           gpu_outputs,
                                            const std::list<EmbeddingStreamPtr>& streams,
                                            int                                  total_batch_size) const {
    auto output_list = py::cast<py::list>(gpu_outputs);
    if (total_batch_size != output_list.size()) {
        std::ostringstream error_msg;
        error_msg << "total batch size not equal to output list: " << total_batch_size << " vs " << output_list.size();
        return absl::InternalError(error_msg.str());
    }
    int index = 0;
    for (auto& stream : streams) {
        if (index + stream->batchSize() > output_list.size()) {
            std::ostringstream error_msg;
            error_msg << "current index exceed output list max index: " << index << ":" << index + stream->batchSize()
                      << "list size: " << output_list.size();
            return absl::InternalError(error_msg.str());
        }
        py::slice slice(index, index + stream->batchSize(), 1);
        auto      res = pyListToTensorMapVec(output_list[slice]);
        stream->updateMapOutput(res);
        index += stream->batchSize();
    }
    return absl::OkStatus();
}

// embedding postprocess output has two vaild values:
// 1. tensor, which shape is [total_batch_size, ...]
// 2. list<map<str, tensor>, which shape is [total_batch_size]
absl::Status EmbeddingExecutor::updateStreams(py::object                           post_process_output,
                                              const std::list<EmbeddingStreamPtr>& streams,
                                              int                                  total_batch_size,
                                              bool                                 overlap) {
    if (pybind11::isinstance<py::list>(post_process_output)) {
        {
            py::gil_scoped_release release;
            cudaSyncAndCheck();
        }
        return slicePyList(post_process_output, streams, total_batch_size);
        // need use python class type to check
    } else if (py::isinstance(post_process_output, torch_type_)) {
        return sliceTensor(post_process_output, streams, total_batch_size, overlap);
    } else {
        return absl::InternalError("unknown output type");
    }
}

absl::StatusOr<py::object>
EmbeddingExecutor::postProcess(const ModelRequest& model_request, const GptModelOutputs& gpu_outputs, bool overlap) {
    using namespace HandlerArgs;

    try {
        if (pooled_output_) {
            return py::object(handler_.attr("score_pooled_rows")(gpu_outputs.all_hidden_states));
        }
        py::dict kwargs;
        if (has_arg(handler_args_, Arg::INPUT_LENGTHS)) {
            kwargs[get_name(Arg::INPUT_LENGTHS)] = model_request.input_lengths;
        }
        if (has_arg(handler_args_, Arg::HIDDEN_STATES)) {
            kwargs[get_name(Arg::HIDDEN_STATES)] = gpu_outputs.all_hidden_states;
        }
        if (has_arg(handler_args_, Arg::INPUT_IDS)) {
            kwargs[get_name(Arg::INPUT_IDS)] = model_request.combo_tokens;
        }
        if (has_arg(handler_args_, Arg::ATTENTION_MASK)) {
            kwargs[get_name(Arg::ATTENTION_MASK)] = py::none();  // mark to be generated by python
        }
        if (has_arg(handler_args_, Arg::MOE_GATING)) {
            py::list moe_gating;
            for (const auto& gating : gpu_outputs.moe_gating) {
                if (gating.defined()) {
                    moe_gating.append(gating);
                } else {
                    moe_gating.append(py::none());
                }
            }
            kwargs[get_name(Arg::MOE_GATING)] = moe_gating;
        }

        py::object output = handler_.attr(overlap ? "extend_forward_on_device" : "extend_forward")(**kwargs);
        return output;
    } catch (const exception& e) {
        return absl::InternalError("meet error when run handler " + std::string(e.what()));
    }
}

void EmbeddingExecutor::drainTensorOutput() {
    if (previous_result_) {
        previous_result_->synchronize();
    }
}

absl::Status EmbeddingExecutor::process(const std::list<EmbeddingStreamPtr>& streams, bool overlap) {
    // TensorHolder retains two generations of host copies. Bound submissions
    // to that same window, including when a non-pipelined request intervenes.
    if (oldest_result_) {
        oldest_result_->synchronize();
        oldest_result_.reset();
    }
    CHECK_AND_RETURN_REF(model_input, gatherModelInput(streams));
    auto            merged_output = std::make_unique<MergedOutput>();
    GptModelOutputs model_output;
    ModelRequest    model_request    = generateOldModelRequest(model_input);
    auto            total_batch_size = model_request.context_batch_size;
    // Rotate host staging once per pipelined batch. A second rotation
    // here could release the preceding batch before its result event.
    if (!overlap) {
        model_->releaseBuffers();
    }
    model_output                                = std::move(model_->forward(model_input));
    const auto             result_process_start = std::chrono::steady_clock::now();
    py::gil_scoped_acquire acquire;
    // for py::list, handler should ensure object to cpu in the python impl,
    // for torch::Tensor, we manually move it to cpu during updateStreams()
    CHECK_AND_RETURN_REF(post, postProcess(model_request, model_output, overlap));
    auto res = updateStreams(post, streams, total_batch_size, overlap);
    if (metrics_reporter_) {
        RtpEmbeddingStageMetricsCollector collector;
        collector.result_process_latency_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - result_process_start).count();
        metrics_reporter_->report<RtpEmbeddingStageMetrics, RtpEmbeddingStageMetricsCollector>(nullptr, &collector);
    }
    model_->releaseBuffers();
    return res;
}

void EmbeddingExecutor::reportMetrics(size_t context_batch_size, size_t combo_token_num, size_t max_seq_len) const {
    if (metrics_reporter_) {
        RtpLLMExecutorMetricsCollector collector;
        collector.context_batch_size  = context_batch_size;
        collector.generate_batch_size = 0;
        collector.execute_token_size  = combo_token_num;
        collector.max_seq_len         = max_seq_len;
        metrics_reporter_->report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(nullptr, &collector);
    }
}

}  // namespace rtp_llm
