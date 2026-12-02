#pragma once

#include "rtp_llm/cpp/multimodal_processor/MultimodalError.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalProcessor.h"

namespace rtp_llm {

class LocalMultimodalProcessor: public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;
    std::vector<int32_t> tokenLengths(const std::vector<MultimodalInput>& inputs) {
        py::gil_scoped_acquire gil;
        if (mm_process_engine_.is_none()) {
            throw std::runtime_error("no mm process engine!");
        }
        return mm_process_engine_.attr("token_lengths")(inputs).cast<std::vector<int32_t>>();
    }

    std::vector<ErrorInfo> updateMultimodalFeaturesBatch(std::vector<std::shared_ptr<GenerateInput>>& inputs) override {
        std::vector<ErrorInfo>                    results(inputs.size(), ErrorInfo::OkStatus());
        std::vector<size_t>                       indices;
        std::vector<std::vector<MultimodalInput>> media;
        std::vector<int64_t>                      request_ids;
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i]->generate_config && inputs[i]->generate_config->calculate_loss) {
                results[i] = ErrorInfo(ErrorCode::MM_NOT_SUPPORTED_ERROR, "cannot calculate loss in multimodal query");
            } else if (!inputs[i]->multimodal_inputs) {
                results[i] = ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "missing multimodal inputs");
            } else {
                indices.push_back(i);
                media.push_back(*inputs[i]->multimodal_inputs);
                request_ids.push_back(inputs[i]->request_id);
            }
        }
        if (indices.empty()) {
            return results;
        }
        // Hold the GIL only for the Python batch call and object extraction;
        // release it before applyMultimodalOutput() performs cudaStreamSynchronize
        // and pinned-memory copies.
        std::vector<std::optional<MultimodalOutput>> converted(indices.size());
        {
            py::gil_scoped_acquire gil;
            if (mm_process_engine_.is_none()) {
                for (auto i : indices) {
                    results[i] = ErrorInfo(ErrorCode::MM_NOT_SUPPORTED_ERROR, "no mm process engine!");
                }
                return results;
            }
            try {
                auto outputs = mm_process_engine_.attr("mm_embedding_batch_cpp")(media, request_ids).cast<py::list>();
                if (outputs.size() != indices.size()) {
                    throw std::runtime_error("local multimodal batch returned the wrong result count");
                }
                for (size_t j = 0; j < indices.size(); ++j) {
                    const auto i = indices[j];
                    try {
                        auto output = outputs[j].cast<py::tuple>();
                        if (output.size() != 3) {
                            throw std::runtime_error("local multimodal batch item tuple must have 3 elements");
                        }
                        if (output[0].is_none()) {
                            const auto message = output[2].cast<std::string>();
                            auto       code    = parseMultimodalErrorCode(output[1].cast<int>());
                            auto       legacy  = parseMultimodalErrorMessage(message);
                            results[i]         = code   ? ErrorInfo(*code, message) :
                                                 legacy ? *legacy :
                                                          ErrorInfo(ErrorCode::MM_PROCESS_ERROR, message);
                        } else {
                            converted[j] = convertResult(output[0]);
                        }
                    } catch (const std::exception& error) {
                        results[i] = ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error.what());
                    }
                }
            } catch (const std::exception& error) {
                for (auto i : indices) {
                    results[i] = ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error.what());
                }
                return results;
            }
        }
        for (size_t j = 0; j < indices.size(); ++j) {
            if (!converted[j].has_value()) {
                continue;
            }
            const auto i = indices[j];
            try {
                results[i] = applyMultimodalOutput(inputs[i], std::move(*converted[j]));
            } catch (const std::exception& error) {
                results[i] = ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error.what());
            }
        }
        return results;
    }

private:
    static MultimodalOutput convertResult(py::handle res) {
        MultimodalOutput output;
        for (auto emb : convertPyObjectToVec(res.attr("embeddings"))) {
            output.mm_features.push_back(convertPyObjectToTensor(emb));
        }
        if (!res.attr("position_ids").is_none()) {
            output.mm_position_ids.emplace();
            for (auto pos : convertPyObjectToVec(res.attr("position_ids"))) {
                output.mm_position_ids->push_back(convertPyObjectToTensor(pos));
            }
        }
        if (!res.attr("extra_input").is_none()) {
            output.mm_extra_input.emplace();
            for (auto extra : convertPyObjectToVec(res.attr("extra_input"))) {
                output.mm_extra_input->push_back(convertPyObjectToTensor(extra));
            }
        }
        if (py::hasattr(res, "feature_hashes") && !res.attr("feature_hashes").is_none()) {
            output.mm_feature_hashes.emplace();
            for (auto hash : convertPyObjectToVec(res.attr("feature_hashes"))) {
                output.mm_feature_hashes->push_back(convertPyObjectToTensor(hash));
            }
        }
        return output;
    }
    ErrorResult<MultimodalOutput> MultimodalEmbedding(const std::vector<rtp_llm::MultimodalInput> mm_inputs,
                                                      std::string                                 ip_port    = "",
                                                      int64_t                                     request_id = 0,
                                                      grpc::ServerContext* server_context = nullptr) {
        if (mm_inputs.size() == 0) {
            return MultimodalOutput();
        } else if (!mm_process_engine_.is_none()) {
            std::vector<std::string>   urls;
            std::vector<int32_t>       types;
            std::vector<torch::Tensor> tensors;
            for (auto& mm_input : mm_inputs) {
                urls.push_back(mm_input.url);
                tensors.push_back(mm_input.tensor);
                types.push_back(mm_input.mm_type);
            }
            try {
                py::gil_scoped_acquire acquire;

                std::vector<py::list> mm_preprocess_configs;
                for (auto& mm_input : mm_inputs) {
                    py::list mm_preprocess_config;
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.width);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.height);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.min_pixels);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.max_pixels);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.fps);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.min_frames);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.max_frames);
                    py::list crop_positions;
                    for (const float& crop_position : mm_input.mm_preprocess_config.crop_positions) {
                        crop_positions.append(crop_position);
                    }
                    mm_preprocess_config.append(crop_positions);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.mm_timeout_ms);
                    mm_preprocess_config.append(mm_input.mm_preprocess_config.max_long_side_pixel);
                    mm_preprocess_configs.push_back(mm_preprocess_config);
                }

                auto res = mm_process_engine_.attr("mm_embedding_cpp")(
                    urls,
                    types,
                    tensors,
                    mm_preprocess_configs,
                    request_id,
                    dashScopeMetadata(server_context, "x-dashscope-uid"),
                    dashScopeMetadata(server_context, "x-dashscope-service"));
                auto mm_embedding_vec = convertPyObjectToVec(res.attr("embeddings"));

                MultimodalOutput           mm_embedding_res;
                std::vector<torch::Tensor> mm_features;
                for (auto& emb : mm_embedding_vec) {
                    mm_features.emplace_back(convertPyObjectToTensor(emb));
                }
                mm_embedding_res.mm_features = mm_features;
                if (py::hasattr(res, "feature_hashes") && !res.attr("feature_hashes").is_none()) {
                    std::vector<torch::Tensor> hashes;
                    for (auto& value : convertPyObjectToVec(res.attr("feature_hashes"))) {
                        hashes.emplace_back(convertPyObjectToTensor(value));
                    }
                    mm_embedding_res.mm_feature_hashes = std::move(hashes);
                }
                auto                       position_id_vec = res.attr("position_ids");
                std::vector<torch::Tensor> position_ids;
                if (!position_id_vec.is_none()) {
                    for (auto& position_id : convertPyObjectToVec(position_id_vec)) {
                        auto pos = convertPyObjectToTensor(position_id);
                        position_ids.emplace_back(pos);
                    }
                    mm_embedding_res.mm_position_ids = position_ids;
                }
                auto                       extra_input_vec = res.attr("extra_input");
                std::vector<torch::Tensor> extra_input;
                if (!extra_input_vec.is_none()) {
                    for (auto& extra_input_item : convertPyObjectToVec(extra_input_vec)) {
                        extra_input.emplace_back(convertPyObjectToTensor(extra_input_item));
                    }
                    mm_embedding_res.mm_extra_input = extra_input;
                }
                return mm_embedding_res;
            } catch (py::error_already_set& e) {
                std::string error_msg = e.what();
                try {
                    py::gil_scoped_acquire gil;
                    py::object             exc = py::reinterpret_borrow<py::object>(e.value());
                    if (exc && py::hasattr(exc, "exception_type")) {
                        const auto exception_type = exc.attr("exception_type").cast<int>();
                        const auto message = py::hasattr(exc, "message") ? exc.attr("message").cast<std::string>() :
                                                                           py::str(exc).cast<std::string>();
                        if (auto error_code = parseMultimodalErrorCode(exception_type)) {
                            return ErrorInfo(*error_code, message);
                        }
                    }
                } catch (...) {
                    // Fall through to the legacy error mapping.
                }
                if (auto error_info = parseMultimodalErrorMessage(error_msg)) {
                    return *error_info;
                }
                return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error_msg);
            }
        } else {
            return ErrorInfo(ErrorCode::MM_NOT_SUPPORTED_ERROR, "no mm process engine!");
        }
    }
};

}  // namespace rtp_llm
