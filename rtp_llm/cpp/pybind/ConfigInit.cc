#define PYBIND11_DETAILED_ERROR_MESSAGES
#include <cmath>
#include <limits>
#include "rtp_llm/cpp/multimodal_processor/MultimodalInputClass.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalTokenUtils.h"
#include "rtp_llm/cpp/pybind/common/blockUtil.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/config/SpecialTokens.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include "rtp_llm/cpp/model_utils/QuantInfo.h"
#include "rtp_llm/cpp/model_utils/activation_types.h"
#include "rtp_llm/cpp/model_utils/layernorm_types.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/config/EplbConfig.h"
#include "rtp_llm/cpp/cache/KVCacheSpecDesc.h"
#include "rtp_llm/cpp/model_utils/RopeCache.h"
#include "pybind11/pybind11.h"
#include "pybind11/cast.h"
#include "pybind11/stl.h"
#include <limits>

#include <algorithm>

namespace py = pybind11;
using namespace rtp_llm;

// Inspect each already-bound input by reference. Extracting individual configs
// and tensors in Python creates a new pybind wrapper for every property read.
static py::object
getPrecomputedFeatures(const py::list& inputs, int default_timeout_ms, int default_type, int tensor_type) {
    py::list tensors;
    int      timeout_ms = 0;
    bool     has_cuda   = false;
    for (const auto& item : inputs) {
        if (!py::isinstance<MultimodalInput>(item)) {
            return py::none();
        }
        const auto& input = item.cast<const MultimodalInput&>();
        if (!input.url.empty() || (input.mm_type != default_type && input.mm_type != tensor_type)
            || !input.tensor.defined()) {
            return py::none();
        }
        const int timeout = input.mm_preprocess_config.mm_timeout_ms;
        timeout_ms        = std::max(timeout_ms, timeout > 0 ? timeout : default_timeout_ms);
        has_cuda          = has_cuda || input.tensor.is_cuda();
        tensors.append(input.tensor);
    }
    return py::make_tuple(std::move(tensors), timeout_ms, has_cuda);
}

static py::list getMultimodalLogStrings(const py::list& inputs) {
    py::list   strings;
    const auto input_type = py::type::of<MultimodalInput>();
    for (const auto& item : inputs) {
        if (py::type::of(item).is(input_type)) {
            strings.append(item.cast<const MultimodalInput&>().to_string());
        } else {
            // Keep ordinary test doubles and subclasses' custom formatting.
            strings.append(item.attr("to_string")());
        }
    }
    return strings;
}

void registerMultimodal(py::module& m) {
    m.def("get_multimodal_token_spans",
          &getMultimodalTokenSpans,
          py::arg("token_ids"),
          py::arg("separators"),
          py::arg("include_separators"));
    pybind11::class_<MultimodalInput>(m, "MultimodalInput")
        .def(pybind11::init<std::string, int32_t, torch::Tensor, MMPreprocessConfig>(),
             py::arg("url"),
             py::arg("mm_type"),
             py::arg("tensor"),
             py::arg("mm_preprocess_config"))
        .def_static("get_precomputed_features", &getPrecomputedFeatures)
        .def_readwrite("url", &MultimodalInput::url)
        .def_readwrite("mm_type", &MultimodalInput::mm_type)
        .def_readwrite("tensor", &MultimodalInput::tensor)
        .def_readwrite("mm_preprocess_config", &MultimodalInput::mm_preprocess_config)
        .def("to_string", &MultimodalInput::to_string)
        .def_static("get_log_strings", &getMultimodalLogStrings)
        .def("cache_key", &MultimodalInput::cache_key)
        .def(pybind11::pickle(
            [](const MultimodalInput& m) {  // __getstate__
                return py::make_tuple(m.url, m.mm_type, m.tensor, m.mm_preprocess_config);
            },
            [](py::tuple t) {  // __setstate__
                return MultimodalInput(t[0].cast<std::string>(),
                                       t[1].cast<int32_t>(),
                                       t[2].cast<torch::Tensor>(),
                                       t[3].cast<MMPreprocessConfig>());
            }));
    pybind11::class_<MMPreprocessConfig>(m, "MMPreprocessConfig")
        .def(pybind11::init<int32_t,
                            int32_t,
                            int32_t,
                            int32_t,
                            int32_t,
                            int32_t,
                            int32_t,
                            std::vector<float>,
                            int32_t,
                            int32_t>(),
             py::arg("width")               = -1,
             py::arg("height")              = -1,
             py::arg("min_pixels")          = -1,
             py::arg("max_pixels")          = -1,
             py::arg("fps")                 = -1,
             py::arg("min_frames")          = -1,
             py::arg("max_frames")          = -1,
             py::arg("crop_positions")      = std::vector<float>{},
             py::arg("mm_timeout_ms")       = -1,
             py::arg("max_long_side_pixel") = -1)
        .def_readwrite("width", &MMPreprocessConfig::width)
        .def_readwrite("height", &MMPreprocessConfig::height)
        .def_readwrite("min_pixels", &MMPreprocessConfig::min_pixels)
        .def_readwrite("max_pixels", &MMPreprocessConfig::max_pixels)
        .def_readwrite("fps", &MMPreprocessConfig::fps)
        .def_readwrite("min_frames", &MMPreprocessConfig::min_frames)
        .def_readwrite("max_frames", &MMPreprocessConfig::max_frames)
        .def_readwrite("crop_positions", &MMPreprocessConfig::crop_positions)
        .def_readwrite("mm_timeout_ms", &MMPreprocessConfig::mm_timeout_ms)
        .def_readwrite("max_long_side_pixel", &MMPreprocessConfig::max_long_side_pixel)
        .def("to_string", &MMPreprocessConfig::to_string)
        .def(pybind11::pickle(
            [](const MMPreprocessConfig& m) {  // __getstate__
                return py::make_tuple(m.width,
                                      m.height,
                                      m.min_pixels,
                                      m.max_pixels,
                                      m.fps,
                                      m.min_frames,
                                      m.max_frames,
                                      m.crop_positions,
                                      m.mm_timeout_ms,
                                      m.max_long_side_pixel);
            },
            [](py::tuple t) {  // __setstate__
                return MMPreprocessConfig(t[0].cast<int32_t>(),
                                          t[1].cast<int32_t>(),
                                          t[2].cast<int32_t>(),
                                          t[3].cast<int32_t>(),
                                          t[4].cast<int32_t>(),
                                          t[5].cast<int32_t>(),
                                          t[6].cast<int32_t>(),
                                          t[7].cast<std::vector<float>>(),
                                          t[8].cast<int32_t>(),
                                          t.size() > 9 ? t[9].cast<int32_t>() : -1);
            }));
}

PYBIND11_MODULE(libth_transformer_config, m) {
    // Register get_block_cache_keys function
    registerCommon(m);
    registerMultimodal(m);

    // Register enums
    py::enum_<HiddenStateCaptureDtype>(m, "HiddenStateCaptureDtype")
        .value("BF16", HiddenStateCaptureDtype::BF16)
        .value("FP8_E4M3", HiddenStateCaptureDtype::FP8_E4M3);

    py::enum_<RoleType>(m, "RoleType")
        .value("PDFUSION", RoleType::PDFUSION)
        .value("PREFILL", RoleType::PREFILL)
        .value("DECODE", RoleType::DECODE)
        .value("VIT", RoleType::VIT)
        .value("FRONTEND", RoleType::FRONTEND);

    py::enum_<VitSeparation>(m, "VitSeparation")
        .value("VIT_SEPARATION_LOCAL", VitSeparation::VIT_SEPARATION_LOCAL)
        .value("VIT_SEPARATION_ROLE", VitSeparation::VIT_SEPARATION_ROLE)
        .value("VIT_SEPARATION_REMOTE", VitSeparation::VIT_SEPARATION_REMOTE);

    py::enum_<EplbMode>(m, "EplbMode")
        .value("NONE", EplbMode::NONE)
        .value("STATS", EplbMode::STATS)
        .value("EPLB", EplbMode::EPLB)
        .value("ALL", EplbMode::ALL);

    py::enum_<KVCacheSpecType>(m, "KVCacheSpecType")
        .value("MHA", KVCacheSpecType::MultiHeadAttention)
        .value("MLA", KVCacheSpecType::MultiHeadLatentAttention)
        .value("LINEAR", KVCacheSpecType::LinearAttention)
        .value("OPAQUE_KV", KVCacheSpecType::OpaqueKV)
        .value("OPAQUE_STATE", KVCacheSpecType::OpaqueState);

    py::enum_<CacheGroupType>(m, "CacheGroupType")
        .value("LINEAR", CacheGroupType::LINEAR)
        .value("FULL", CacheGroupType::FULL)
        .value("SWA", CacheGroupType::SWA);

    py::enum_<CacheMemoryPlacement>(m, "CacheMemoryPlacement")
        .value("DEVICE", CacheMemoryPlacement::DEVICE)
        .value("HOST", CacheMemoryPlacement::HOST)
        .value("HOST_PINNED", CacheMemoryPlacement::HOST_PINNED);

    py::enum_<CpBlockMappingMode>(m, "CpBlockMappingMode")
        .value("NONE", CpBlockMappingMode::NONE)
        .value("BLOCK_ROUND_ROBIN", CpBlockMappingMode::BLOCK_ROUND_ROBIN)
        .value("COMPACT_LAST_RANK", CpBlockMappingMode::COMPACT_LAST_RANK);

    py::enum_<CpBlockSliceMode>(m, "CpBlockSliceMode")
        .value("NONE", CpBlockSliceMode::NONE)
        .value("EQUAL_BYTES", CpBlockSliceMode::EQUAL_BYTES)
        .value("PAYLOAD_BYTES", CpBlockSliceMode::PAYLOAD_BYTES);

    py::enum_<OpaqueBlockEntryCountMode>(m, "OpaqueBlockEntryCountMode")
        .value("EXPLICIT", OpaqueBlockEntryCountMode::EXPLICIT)
        .value("KERNEL_BLOCK_COMPRESSED", OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED)
        .value("STATE_RING", OpaqueBlockEntryCountMode::STATE_RING);

    py::enum_<TpCacheTransferMode>(m, "TpCacheTransferMode")
        .value("LEGACY", TpCacheTransferMode::LEGACY)
        .value("REPLICATED", TpCacheTransferMode::REPLICATED)
        .value("MHA_HEADS", TpCacheTransferMode::MHA_HEADS)
        .value("LINEAR_QKV", TpCacheTransferMode::LINEAR_QKV);

    py::enum_<CpPrefillSliceLayout>(m, "CpPrefillSliceLayout")
        .value("NONE", CpPrefillSliceLayout::NONE)
        .value("PAYLOAD", CpPrefillSliceLayout::PAYLOAD)
        .value("BLOCK_STRIDE", CpPrefillSliceLayout::BLOCK_STRIDE);

    py::enum_<CPRotateMethod>(m, "CPRotateMethod")
        .value("DISABLED", CPRotateMethod::DISABLED)
        .value("ALL_GATHER", CPRotateMethod::ALL_GATHER)
        .value("ALL_GATHER_WITH_OVERLAP", CPRotateMethod::ALL_GATHER_WITH_OVERLAP)
        .value("ALLTOALL", CPRotateMethod::ALLTOALL)
        .value("PREFILL_CP", CPRotateMethod::PREFILL_CP)
        .value("UNKNOWN", CPRotateMethod::UNKNOWN)
        .export_values();

    py::enum_<CPAllGatherImpl>(m, "CPAllGatherImpl")
        .value("LEGACY", CPAllGatherImpl::LEGACY)
        .value("FUSED", CPAllGatherImpl::FUSED)
        .export_values();

    py::enum_<FMHAType>(m, "FMHAType")
        .value("FLASH_INFER", FMHAType::FLASH_INFER)
        .value("NONE", FMHAType::NONE)
        .value("OPEN_SOURCE", FMHAType::OPEN_SOURCE)
        .value("PAGED_OPEN_SOURCE", FMHAType::PAGED_OPEN_SOURCE)
        .value("PAGED_FLASHINFER_TRT_FMHA_V2", FMHAType::PAGED_FLASHINFER_TRT_FMHA_V2)
        .value("FLASHINFER_TRT_FMHA_V2", FMHAType::FLASHINFER_TRT_FMHA_V2)
        .value("XQA", FMHAType::XQA)
        .value("AITER_PREFILL", FMHAType::AITER_PREFILL)
        .value("AITER_ASM_PREFILL", FMHAType::AITER_ASM_PREFILL)
        .value("AITER_PAGED_PREFILL", FMHAType::AITER_PAGED_PREFILL)
        .value("AITER_DECODE", FMHAType::AITER_DECODE)
        .value("AITER_ASM_DECODE", FMHAType::AITER_ASM_DECODE)
        .value("AITER_TRITON_DECODE", FMHAType::AITER_TRITON_DECODE)
        .value("PY_FLASHINFER_PREFILL_PAGED", FMHAType::PY_FLASHINFER_PREFILL_PAGED)
        .value("PY_FLASHINFER_PREFILL_RAGGED", FMHAType::PY_FLASHINFER_PREFILL_RAGGED)
        .value("PY_FLASHINFER_DECODE", FMHAType::PY_FLASHINFER_DECODE)
        .value("CP_FLASH_INFER", FMHAType::CP_FLASH_INFER)
        .value("FLASHINFER_MLA_PREFILL", FMHAType::FLASHINFER_MLA_PREFILL)
        .value("FLASHINFER_MLA_DECODE", FMHAType::FLASHINFER_MLA_DECODE)
        .value("SPARSE_FLASHMLA", FMHAType::SPARSE_FLASHMLA)
        .value("CP_SPARSE_FLASHMLA", FMHAType::CP_SPARSE_FLASHMLA)
        .value("HEADWISE", FMHAType::HEADWISE);

    // Register LayerNormType enum
    py::enum_<LayerNormType>(m, "LayerNormType")
        .value("pre_layernorm", LayerNormType::pre_layernorm)
        .value("post_layernorm", LayerNormType::post_layernorm)
        .value("invalid_type", LayerNormType::invalid_type);

    // Register NormType enum
    py::enum_<NormType>(m, "NormType")
        .value("layernorm", NormType::layernorm)
        .value("rmsnorm", NormType::rmsnorm)
        .value("alphanorm", NormType::alphanorm)
        .value("add_bias", NormType::add_bias)
        .value("invalid_type", NormType::invalid_type);

    // Register ActivationType enum
    py::enum_<ActivationType>(m, "ActivationType")
        .value("Gelu", ActivationType::Gelu)
        .value("Relu", ActivationType::Relu)
        .value("Silu", ActivationType::Silu)
        .value("Swiglu", ActivationType::Swiglu)
        .value("Geglu", ActivationType::Geglu)
        .value("Identity", ActivationType::Identity)
        .value("GeluNoneApproximate", ActivationType::GeluNoneApproximate)
        .value("GeGluNoneApproximate", ActivationType::GeGluNoneApproximate)
        .value("Sigmoid", ActivationType::Sigmoid)
        .value("InvalidType", ActivationType::InvalidType);

    // Register TaskType enum
    py::enum_<TaskType>(m, "TaskType")
        .value("DENSE_EMBEDDING", TaskType::DENSE_EMBEDDING)
        .value("ALL_EMBEDDING", TaskType::ALL_EMBEDDING)
        .value("SPARSE_EMBEDDING", TaskType::SPARSE_EMBEDDING)
        .value("COLBERT_EMBEDDING", TaskType::COLBERT_EMBEDDING)
        .value("LANGUAGE_MODEL", TaskType::LANGUAGE_MODEL)
        .value("SEQ_CLASSIFICATION", TaskType::SEQ_CLASSIFICATION)
        .value("RERANKER", TaskType::RERANKER)
        .value("LINEAR_SOFTMAX", TaskType::LINEAR_SOFTMAX)
        .value("BGE_M3", TaskType::BGE_M3);

    // Register ArpcConfig
    py::class_<ArpcConfig>(m, "ArpcConfig")
        .def(py::init<>())
        .def_readwrite("threadNum", &ArpcConfig::threadNum)
        .def_readwrite("queueNum", &ArpcConfig::queueNum)
        .def_readwrite("ioThreadNum", &ArpcConfig::ioThreadNum)
        .def("to_string", &ArpcConfig::to_string)
        .def(py::pickle(
            [](const ArpcConfig& self) { return py::make_tuple(self.threadNum, self.queueNum, self.ioThreadNum); },
            [](py::tuple t) {
                if (t.size() != 3)
                    throw std::runtime_error("Invalid state!");
                ArpcConfig c;
                try {
                    c.threadNum   = t[0].cast<int>();
                    c.queueNum    = t[1].cast<int>();
                    c.ioThreadNum = t[2].cast<int>();
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("ArpcConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    pybind11::class_<GrpcConfig>(m, "GrpcConfig")
        .def(pybind11::init<>())  // Default constructor
        .def(pybind11::init<const std::string&>(),
             pybind11::arg("json_str"))  // JSON string constructor
        .def_readwrite("max_server_pollers", &GrpcConfig::max_server_pollers)
        .def_readwrite("grpc_keepalive_time_ms", &GrpcConfig::grpc_keepalive_time_ms)
        .def_readwrite("grpc_keepalive_timeout_ms", &GrpcConfig::grpc_keepalive_timeout_ms)
        .def("to_string", &GrpcConfig::to_string)
        .def("from_json", &GrpcConfig::from_json, "Initialize from JSON string")
        .def("get_client_config", &GrpcConfig::get_client_config)
        .def("get_server_config", &GrpcConfig::get_server_config)
        .def(py::pickle(
            [](const GrpcConfig& self) {
                // Convert maps to Python dicts for serialization
                py::dict client_dict;
                py::dict server_dict;
                auto     client_config = self.get_client_config();
                auto     server_config = self.get_server_config();
                for (const auto& pair : client_config) {
                    client_dict[py::str(pair.first)] = pair.second;
                }
                for (const auto& pair : server_config) {
                    server_dict[py::str(pair.first)] = pair.second;
                }
                return py::make_tuple(client_dict,
                                      server_dict,
                                      self.max_server_pollers,
                                      self.grpc_keepalive_time_ms,
                                      self.grpc_keepalive_timeout_ms);
            },
            [](py::tuple t) {
                if (t.size() != 2 && t.size() != 3 && t.size() != 5)
                    throw std::runtime_error("Invalid state!");
                GrpcConfig c;
                try {
                    py::dict client_dict = t[0].cast<py::dict>();
                    py::dict server_dict = t[1].cast<py::dict>();
                    int      max_pollers = (t.size() >= 3) ? t[2].cast<int>() : 0;
                    if (t.size() == 5) {
                        c.grpc_keepalive_time_ms    = t[3].cast<int>();
                        c.grpc_keepalive_timeout_ms = t[4].cast<int>();
                    }

                    // Convert Python dicts to JSON string
                    std::ostringstream oss;
                    oss << "{\"client_config\": {";
                    bool first = true;
                    for (auto item : client_dict) {
                        if (!first)
                            oss << ", ";
                        first = false;
                        oss << "\"" << py::str(item.first).cast<std::string>() << "\": " << py::cast<int>(item.second);
                    }
                    oss << "}, \"server_config\": {";
                    first = true;
                    for (auto item : server_dict) {
                        if (!first)
                            oss << ", ";
                        first = false;
                        oss << "\"" << py::str(item.first).cast<std::string>() << "\": " << py::cast<int>(item.second);
                    }
                    oss << "}";
                    if (max_pollers > 0) {
                        oss << ", \"max_server_pollers\": " << max_pollers;
                    }
                    oss << "}";
                    c.from_json(oss.str());
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("GrpcConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    pybind11::class_<DashScGrpcConfig>(m, "DashScGrpcConfig")
        .def(pybind11::init<>())
        .def(pybind11::init<const std::string&>(), pybind11::arg("json_str"))
        .def("to_string", &DashScGrpcConfig::to_string)
        .def("from_json", &DashScGrpcConfig::from_json)
        .def("get_client_config", &DashScGrpcConfig::get_client_config)
        .def("get_server_config", &DashScGrpcConfig::get_server_config)
        .def(py::pickle(
            [](const DashScGrpcConfig& self) {
                py::dict client_dict;
                py::dict server_dict;
                for (const auto& pair : self.get_client_config()) {
                    client_dict[py::str(pair.first)] = pair.second;
                }
                for (const auto& pair : self.get_server_config()) {
                    server_dict[py::str(pair.first)] = pair.second;
                }
                return py::make_tuple(client_dict, server_dict);
            },
            [](py::tuple t) {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid DashScGrpcConfig state!");
                DashScGrpcConfig c;
                try {
                    py::dict           client_dict = t[0].cast<py::dict>();
                    py::dict           server_dict = t[1].cast<py::dict>();
                    std::ostringstream oss;
                    oss << "{\"client_config\": {";
                    bool first = true;
                    for (auto item : client_dict) {
                        if (!first)
                            oss << ", ";
                        first = false;
                        oss << "\"" << py::str(item.first).cast<std::string>() << "\": " << py::cast<int>(item.second);
                    }
                    oss << "}, \"server_config\": {";
                    first = true;
                    for (auto item : server_dict) {
                        if (!first)
                            oss << ", ";
                        first = false;
                        oss << "\"" << py::str(item.first).cast<std::string>() << "\": " << py::cast<int>(item.second);
                    }
                    oss << "}";
                    c.from_json(oss.str());
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("DashScGrpcConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register ConcurrencyConfig
    py::class_<ConcurrencyConfig>(m, "ConcurrencyConfig")
        .def(py::init<>())
        .def_readwrite("concurrency_with_block", &ConcurrencyConfig::concurrency_with_block)
        .def_readwrite("concurrency_limit", &ConcurrencyConfig::concurrency_limit)
        .def("to_string", &ConcurrencyConfig::to_string)
        .def(py::pickle(
            [](const ConcurrencyConfig& self) {
                return py::make_tuple(self.concurrency_with_block, self.concurrency_limit);
            },
            [](py::tuple t) {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid state!");
                ConcurrencyConfig c;
                try {
                    c.concurrency_with_block = t[0].cast<int>();
                    c.concurrency_limit      = t[1].cast<int>();
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("ConcurrencyConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register FMHAConfig
    py::class_<FMHAConfig>(m, "FMHAConfig")
        .def(py::init<>())
        .def_readwrite("enable_flashinfer_trtllm_gen", &FMHAConfig::enable_flashinfer_trtllm_gen)
        .def_readwrite("enable_flashinfer_trt_fmha_v2", &FMHAConfig::enable_flashinfer_trt_fmha_v2)
        .def_readwrite("enable_paged_flashinfer_trt_fmha_v2", &FMHAConfig::enable_paged_flashinfer_trt_fmha_v2)
        .def_readwrite("enable_open_source_fmha", &FMHAConfig::enable_open_source_fmha)
        .def_readwrite("disable_flashinfer_native", &FMHAConfig::disable_flashinfer_native)
        .def_readwrite("disable_flashinfer_hybrid_prefill", &FMHAConfig::disable_flashinfer_hybrid_prefill)
        .def_readwrite("enable_xqa", &FMHAConfig::enable_xqa)
        .def_readwrite("use_aiter_pa", &FMHAConfig::use_aiter_pa)
        .def_readwrite("use_asm_pa", &FMHAConfig::use_asm_pa)
        .def_readwrite("use_triton_pa", &FMHAConfig::use_triton_pa)
        .def_readwrite("deterministic_gemm", &FMHAConfig::deterministic_gemm)
        .def_readwrite("indexer_native_mtp", &FMHAConfig::indexer_native_mtp)
        .def_readwrite("absorb_opt_len", &FMHAConfig::absorb_opt_len)
        .def("to_string", &FMHAConfig::to_string)
        .def(py::pickle(
            [](const FMHAConfig& self) {
                return py::make_tuple(self.enable_flashinfer_trt_fmha_v2,
                                      self.enable_paged_flashinfer_trt_fmha_v2,
                                      self.enable_open_source_fmha,
                                      self.disable_flashinfer_native,
                                      self.enable_xqa,
                                      self.use_aiter_pa,
                                      self.use_asm_pa,
                                      self.use_triton_pa,
                                      self.absorb_opt_len,
                                      self.enable_flashinfer_trtllm_gen,
                                      self.disable_flashinfer_hybrid_prefill,
                                      self.deterministic_gemm,
                                      self.indexer_native_mtp);
            },
            [](py::tuple t) {
                if (t.size() < 11 || t.size() > 13)
                    throw std::runtime_error("FMHAConfig: expected 11- to 13-element state, got "
                                             + std::to_string(t.size()));
                FMHAConfig c;
                try {
                    c.enable_flashinfer_trt_fmha_v2       = t[0].cast<bool>();
                    c.enable_paged_flashinfer_trt_fmha_v2 = t[1].cast<bool>();
                    c.enable_open_source_fmha             = t[2].cast<bool>();
                    c.disable_flashinfer_native           = t[3].cast<bool>();
                    c.enable_xqa                          = t[4].cast<bool>();
                    c.use_aiter_pa                        = t[5].cast<bool>();
                    c.use_asm_pa                          = t[6].cast<bool>();
                    c.use_triton_pa                       = t[7].cast<bool>();
                    c.absorb_opt_len                      = t[8].cast<int64_t>();
                    c.enable_flashinfer_trtllm_gen        = t[9].cast<bool>();
                    c.disable_flashinfer_hybrid_prefill   = t[10].cast<bool>();
                    if (t.size() >= 12)
                        c.deterministic_gemm = t[11].cast<bool>();
                    if (t.size() == 13)
                        c.indexer_native_mtp = t[12].cast<bool>();
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("FMHAConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register KVCacheConfig
    py::class_<KVCacheConfig>(m, "KVCacheConfig")
        .def(py::init<>())
        .def_readwrite("reuse_cache", &KVCacheConfig::reuse_cache)
        .def_readwrite("enable_remote_cache", &KVCacheConfig::enable_remote_cache)
        .def_readwrite("enable_device_cache", &KVCacheConfig::enable_device_cache)
        .def_readwrite("enable_crc", &KVCacheConfig::enable_crc)
        .def_readwrite("multi_task_prompt", &KVCacheConfig::multi_task_prompt)
        .def_readwrite("multi_task_prompt_str", &KVCacheConfig::multi_task_prompt_str)
        .def_readwrite("multi_task_prompt_tokens", &KVCacheConfig::multi_task_prompt_tokens)
        .def_readwrite("reserve_block_ratio", &KVCacheConfig::reserve_block_ratio)
        .def_readwrite("memory_cache_size_mb", &KVCacheConfig::memory_cache_size_mb)
        .def_readwrite("memory_cache_swa_block_ratio", &KVCacheConfig::memory_cache_swa_block_ratio)
        .def_readwrite("dsv41_decoder_swa_pool_blocks", &KVCacheConfig::dsv41_decoder_swa_pool_blocks)
        .def_readwrite("device_host_timeout_ms", &KVCacheConfig::device_host_timeout_ms)
        .def_readwrite("disk_cache_paths", &KVCacheConfig::disk_cache_paths)
        .def_readwrite("disk_cache_size_mb", &KVCacheConfig::disk_cache_size_mb)
        .def_readwrite("disk_cache_buffered_io", &KVCacheConfig::disk_cache_buffered_io)
        .def_readwrite("disk_to_device_timeout_ms", &KVCacheConfig::disk_to_device_timeout_ms)
        .def_readwrite("host_to_disk_timeout_ms", &KVCacheConfig::host_to_disk_timeout_ms)
        .def_readwrite("block_tree_last_tier_evict_strategy", &KVCacheConfig::block_tree_last_tier_evict_strategy)
        .def_readwrite("device_cache_evict_max_pending_bytes", &KVCacheConfig::device_cache_evict_max_pending_bytes)
        .def_readwrite("host_cache_evict_max_pending_bytes", &KVCacheConfig::host_cache_evict_max_pending_bytes)
        .def_readwrite("disk_cache_staging_block_count", &KVCacheConfig::disk_cache_staging_block_count)
        .def_readwrite("disk_cache_full_staging_block_count", &KVCacheConfig::disk_cache_full_staging_block_count)
        .def_readwrite("disk_cache_swa_staging_block_count", &KVCacheConfig::disk_cache_swa_staging_block_count)
        .def_readwrite("disk_cache_linear_staging_block_count", &KVCacheConfig::disk_cache_linear_staging_block_count)
        .def_readwrite("memory_cache_max_descriptors_per_transfer_batch",
                       &KVCacheConfig::memory_cache_max_descriptors_per_transfer_batch)
        .def_readwrite("block_tree_task_pool_size", &KVCacheConfig::block_tree_task_pool_size)
        .def_readwrite("block_tree_transfer_worker_count", &KVCacheConfig::block_tree_transfer_worker_count)
        .def_readwrite("block_tree_business_queue_max_size", &KVCacheConfig::block_tree_business_queue_max_size)
        .def_readwrite("block_tree_transfer_queue_max_size", &KVCacheConfig::block_tree_transfer_queue_max_size)
        .def_readwrite("block_tree_frozen_force_release_timeout_ms",
                       &KVCacheConfig::block_tree_frozen_force_release_timeout_ms)
        .def_readwrite("block_tree_device_evict_low_watermark_ratio",
                       &KVCacheConfig::block_tree_device_evict_low_watermark_ratio)
        .def_readwrite("block_tree_device_evict_high_watermark_ratio",
                       &KVCacheConfig::block_tree_device_evict_high_watermark_ratio)
        .def_readwrite("block_tree_memory_evict_low_watermark_ratio",
                       &KVCacheConfig::block_tree_memory_evict_low_watermark_ratio)
        .def_readwrite("block_tree_memory_evict_high_watermark_ratio",
                       &KVCacheConfig::block_tree_memory_evict_high_watermark_ratio)
        .def_readwrite("block_tree_disk_evict_low_watermark_ratio",
                       &KVCacheConfig::block_tree_disk_evict_low_watermark_ratio)
        .def_readwrite("block_tree_disk_evict_high_watermark_ratio",
                       &KVCacheConfig::block_tree_disk_evict_high_watermark_ratio)
        .def_readwrite("reuse_cache_tail_blocks", &KVCacheConfig::reuse_cache_tail_blocks)
        .def_readwrite("linear_pool_blocks", &KVCacheConfig::linear_pool_blocks)
        .def_readwrite("swa_pool_blocks", &KVCacheConfig::swa_pool_blocks)
        .def_readwrite("enable_linear_cache_reclaim", &KVCacheConfig::enable_linear_cache_reclaim)
        .def_readwrite("kv_cache_pool_block_weights", &KVCacheConfig::kv_cache_pool_block_weights)
        .def_readwrite("fp8_kv_cache", &KVCacheConfig::fp8_kv_cache)
        .def_readwrite("ssm_state_dtype", &KVCacheConfig::ssm_state_dtype)
        .def_readwrite("kv_cache_mem_mb", &KVCacheConfig::kv_cache_mem_mb)
        .def_readwrite("target_initialize_gpu_growth_bytes", &KVCacheConfig::target_initialize_gpu_growth_bytes)
        .def_readwrite("draft_initialize_gpu_growth_bytes", &KVCacheConfig::draft_initialize_gpu_growth_bytes)
        .def_readwrite("seq_size_per_block", &KVCacheConfig::seq_size_per_block)
        .def_readwrite("kernel_seq_size_per_block", &KVCacheConfig::kernel_seq_size_per_block)
        .def_readwrite("test_block_num", &KVCacheConfig::test_block_num)
        .def_readwrite("enable_sparse_kv_offload", &KVCacheConfig::enable_sparse_kv_offload)
        .def_readwrite("sparse_kv_offload_host_mb_per_rank", &KVCacheConfig::sparse_kv_offload_host_mb_per_rank)
        .def_readwrite("sparse_kv_offload_hot_rows", &KVCacheConfig::sparse_kv_offload_hot_rows)
        .def_readwrite("sparse_kv_offload_policy", &KVCacheConfig::sparse_kv_offload_policy)
        .def_readwrite("enable_memory_cache", &KVCacheConfig::enable_memory_cache)
        .def_readwrite("enable_disk_cache", &KVCacheConfig::enable_disk_cache)
        .def_readwrite("device_eviction_policy", &KVCacheConfig::device_eviction_policy)
        .def_readwrite("memory_eviction_policy", &KVCacheConfig::memory_eviction_policy)
        .def_readwrite("disk_eviction_policy", &KVCacheConfig::disk_eviction_policy)
        .def_readwrite("dsv4_fixed_pool_blocks", &KVCacheConfig::dsv4_fixed_pool_blocks)
        .def_readwrite("dsv4_hca_state_pool_blocks", &KVCacheConfig::dsv4_hca_state_pool_blocks)
        .def_readwrite("kvcm_enable_vipserver", &KVCacheConfig::kvcm_enable_vipserver)
        .def_readwrite("kvcm_vipserver_domain", &KVCacheConfig::kvcm_vipserver_domain)
        .def_readwrite("kvcm_server_address", &KVCacheConfig::kvcm_server_address)
        .def_readwrite("kvcm_instance_group", &KVCacheConfig::kvcm_instance_group)
        .def_readwrite("kvcm_task_timeout_ms", &KVCacheConfig::kvcm_task_timeout_ms)
        .def_readwrite("kvcm_meta_channel_retry_time", &KVCacheConfig::kvcm_meta_channel_retry_time)
        .def_readwrite("kvcm_meta_channel_connection_timeout", &KVCacheConfig::kvcm_meta_channel_connection_timeout)
        .def_readwrite("kvcm_meta_channel_call_timeout", &KVCacheConfig::kvcm_meta_channel_call_timeout)
        .def_readwrite("kvcm_storage_thread_num", &KVCacheConfig::kvcm_storage_thread_num)
        .def_readwrite("kvcm_storage_queue_size", &KVCacheConfig::kvcm_storage_queue_size)
        .def_readwrite("kvcm_put_timeout_ms", &KVCacheConfig::kvcm_put_timeout_ms)
        .def_readwrite("kvcm_get_timeout_ms", &KVCacheConfig::kvcm_get_timeout_ms)
        .def_readwrite("kvcm_model_sdk_config", &KVCacheConfig::kvcm_model_sdk_config)
        .def_readwrite("kvcm_model_user_data", &KVCacheConfig::kvcm_model_user_data)
        .def_readwrite("kvcm_model_extra_info", &KVCacheConfig::kvcm_model_extra_info)
        .def_readwrite("kvcm_instance_id_salt", &KVCacheConfig::kvcm_instance_id_salt)
        .def_readwrite("kvcm_asyncwrapper_thread_num", &KVCacheConfig::kvcm_asyncwrapper_thread_num)
        .def_readwrite("kvcm_asyncwrapper_queue_size", &KVCacheConfig::kvcm_asyncwrapper_queue_size)
        .def_readwrite("kvcm_get_broadcast_timeout", &KVCacheConfig::kvcm_get_broadcast_timeout)
        .def_readwrite("kvcm_put_broadcast_timeout", &KVCacheConfig::kvcm_put_broadcast_timeout)
        .def_readwrite("kvcm_client_config", &KVCacheConfig::kvcm_client_config)
        // Legacy Python configuration names share the canonical KVCM members.
        .def_readwrite("reco_enable_vipserver", &KVCacheConfig::kvcm_enable_vipserver)
        .def_readwrite("reco_vipserver_domain", &KVCacheConfig::kvcm_vipserver_domain)
        .def_readwrite("reco_server_address", &KVCacheConfig::kvcm_server_address)
        .def_readwrite("reco_instance_group", &KVCacheConfig::kvcm_instance_group)
        .def_readwrite("reco_meta_channel_retry_time", &KVCacheConfig::kvcm_meta_channel_retry_time)
        .def_readwrite("reco_meta_channel_connection_timeout", &KVCacheConfig::kvcm_meta_channel_connection_timeout)
        .def_readwrite("reco_meta_channel_call_timeout", &KVCacheConfig::kvcm_meta_channel_call_timeout)
        .def_readwrite("reco_storage_thread_num", &KVCacheConfig::kvcm_storage_thread_num)
        .def_readwrite("reco_storage_queue_size", &KVCacheConfig::kvcm_storage_queue_size)
        .def_readwrite("reco_put_timeout_ms", &KVCacheConfig::kvcm_put_timeout_ms)
        .def_readwrite("reco_get_timeout_ms", &KVCacheConfig::kvcm_get_timeout_ms)
        .def_readwrite("reco_model_sdk_config", &KVCacheConfig::kvcm_model_sdk_config)
        .def_readwrite("reco_model_user_data", &KVCacheConfig::kvcm_model_user_data)
        .def_readwrite("reco_model_extra_info", &KVCacheConfig::kvcm_model_extra_info)
        .def_readwrite("reco_instance_id_salt", &KVCacheConfig::kvcm_instance_id_salt)
        .def_readwrite("reco_asyncwrapper_thread_num", &KVCacheConfig::kvcm_asyncwrapper_thread_num)
        .def_readwrite("reco_asyncwrapper_queue_size", &KVCacheConfig::kvcm_asyncwrapper_queue_size)
        .def_readwrite("reco_get_broadcast_timeout", &KVCacheConfig::kvcm_get_broadcast_timeout)
        .def_readwrite("reco_put_broadcast_timeout", &KVCacheConfig::kvcm_put_broadcast_timeout)
        .def_readwrite("reco_client_config", &KVCacheConfig::kvcm_client_config)
        .def_readwrite("block_tree_full_prefix_scan_interval_ms",
                       &KVCacheConfig::block_tree_full_prefix_scan_interval_ms)
        .def("insertMultiTaskPromptTokens", &KVCacheConfig::insertMultiTaskPromptTokens)
        .def("to_string", &KVCacheConfig::to_string)
        .def_readwrite("kv_cache_event_publisher_type", &KVCacheConfig::kv_cache_event_publisher_type)
        .def_readwrite("kv_cache_event_manager_endpoint", &KVCacheConfig::kv_cache_event_manager_endpoint)
        .def_readwrite("kv_cache_event_instance_group", &KVCacheConfig::kv_cache_event_instance_group)
        .def_readwrite("kv_cache_event_instance_id", &KVCacheConfig::kv_cache_event_instance_id)
        .def_readwrite("kv_cache_event_host_ip_port", &KVCacheConfig::kv_cache_event_host_ip_port)
        .def_readwrite("kv_cache_event_snapshot_interval_ms", &KVCacheConfig::kv_cache_event_snapshot_interval_ms)
        .def(py::pickle(
            [](const KVCacheConfig& self) {
                return py::make_tuple(std::string("KVCacheConfig"),
                                      30,
                                      self.reuse_cache,
                                      self.multi_task_prompt,
                                      self.multi_task_prompt_str,
                                      self.multi_task_prompt_tokens,
                                      self.reserve_block_ratio,
                                      py::int_(16),
                                      self.memory_cache_size_mb,
                                      self.device_host_timeout_ms,
                                      self.reuse_cache_tail_blocks,
                                      self.fp8_kv_cache,
                                      self.ssm_state_dtype,
                                      self.kv_cache_mem_mb,
                                      self.seq_size_per_block,
                                      self.kernel_seq_size_per_block,
                                      self.test_block_num,
                                      py::int_(-1),
                                      self.enable_device_cache,
                                      self.enable_memory_cache,
                                      self.enable_disk_cache,
                                      self.enable_remote_cache,
                                      self.disk_cache_paths,
                                      self.disk_cache_size_mb,
                                      self.disk_cache_buffered_io,
                                      self.disk_to_device_timeout_ms,
                                      self.disk_cache_staging_block_count,
                                      self.device_eviction_policy,
                                      self.memory_eviction_policy,
                                      self.disk_eviction_policy,
                                      self.kvcm_enable_vipserver,
                                      self.kvcm_vipserver_domain,
                                      self.kvcm_server_address,
                                      self.kvcm_instance_group,
                                      self.kvcm_meta_channel_retry_time,
                                      self.kvcm_meta_channel_connection_timeout,
                                      self.kvcm_meta_channel_call_timeout,
                                      self.kvcm_storage_thread_num,
                                      self.kvcm_storage_queue_size,
                                      self.kvcm_put_timeout_ms,
                                      self.kvcm_get_timeout_ms,
                                      self.kvcm_model_sdk_config,
                                      self.kvcm_model_user_data,
                                      self.kvcm_model_extra_info,
                                      self.kvcm_instance_id_salt,
                                      self.kvcm_asyncwrapper_thread_num,
                                      self.kvcm_asyncwrapper_queue_size,
                                      self.kvcm_get_broadcast_timeout,
                                      self.kvcm_put_broadcast_timeout,
                                      self.kvcm_client_config,
                                      self.memory_cache_max_descriptors_per_transfer_batch,
                                      self.dsv4_fixed_pool_blocks,
                                      self.dsv4_hca_state_pool_blocks,
                                      self.block_tree_full_prefix_scan_interval_ms,
                                      self.block_tree_transfer_worker_count,
                                      self.block_tree_business_queue_max_size,
                                      self.block_tree_transfer_queue_max_size,
                                      self.block_tree_device_evict_low_watermark_ratio,
                                      self.block_tree_device_evict_high_watermark_ratio,
                                      self.block_tree_memory_evict_low_watermark_ratio,
                                      self.block_tree_memory_evict_high_watermark_ratio,
                                      self.block_tree_disk_evict_low_watermark_ratio,
                                      self.block_tree_disk_evict_high_watermark_ratio,
                                      self.kv_cache_event_publisher_type,
                                      self.kv_cache_event_manager_endpoint,
                                      self.kv_cache_event_instance_group,
                                      self.kv_cache_event_instance_id,
                                      self.kv_cache_event_host_ip_port,
                                      self.enable_crc,
                                      self.linear_pool_blocks,
                                      self.swa_pool_blocks,
                                      self.memory_cache_swa_block_ratio,
                                      self.dsv41_decoder_swa_pool_blocks,
                                      self.kvcm_task_timeout_ms,
                                      self.kv_cache_event_snapshot_interval_ms,
                                      self.host_to_disk_timeout_ms,
                                      self.host_cache_evict_max_pending_bytes,
                                      self.block_tree_task_pool_size,
                                      self.block_tree_frozen_force_release_timeout_ms,
                                      // v24 appends the linear history reclaim flag and v25
                                      // the per-pool block weights at the tail so indices 0-78
                                      // stay identical to main's v23.
                                      self.enable_linear_cache_reclaim,
                                      self.kv_cache_pool_block_weights,
                                      self.block_tree_last_tier_evict_strategy,
                                      self.device_cache_evict_max_pending_bytes,
                                      self.disk_cache_full_staging_block_count,
                                      self.disk_cache_swa_staging_block_count,
                                      self.disk_cache_linear_staging_block_count,
                                      self.enable_sparse_kv_offload,
                                      self.sparse_kv_offload_host_mb_per_rank,
                                      self.sparse_kv_offload_hot_rows,
                                      self.sparse_kv_offload_policy);
            },
            [](py::tuple t) {
                // Main's v29 has three staging fields. The offload branch's v29
                // instead appended four offload fields to v28. v30 carries both.
                const int wire_version = t.size() > 1 && py::isinstance<py::int_>(t[1]) ? t[1].cast<int>() : -1;
                const bool has_v30_offload = wire_version == 30 && t.size() == 90;
                const bool has_v29_offload = wire_version == 29 && t.size() == 87;
                py::tuple  offload_fields;
                if (has_v30_offload || has_v29_offload) {
                    const auto offset = t.size() - 4;
                    offload_fields    = t[py::slice(offset, t.size(), 1)].cast<py::tuple>();
                    t                 = t[py::slice(0, offset, 1)].cast<py::tuple>();
                    t[1]              = py::int_(has_v30_offload ? 29 : 28);
                }
                // Pickle version ladder after merging main #1643 (dsv41 btc):
                // v9  = ours enable_linear_cache_reclaim (size 71);
                // v10 = ours reclaim + pool weights (size 72) or reclaim +
                //       main's pool budgets (size 73);
                // v11 = ours reclaim + weights + main's pool budgets (size 74);
                // v24 = main's v23 (79 fields) + enable_linear_cache_reclaim appended
                //       at the tail (size 80), keeping main's indices untouched;
                // v25 = v24 + kv_cache_pool_block_weights appended at the tail
                //       (size 81).
                // Each step strips its tail fields and steps the version down so
                // both families' older states keep decoding through main's ladder.
                const py::tuple extended_state = t;
                const auto extended_version = t.size() > 1 && py::isinstance<py::int_>(t[1]) ? t[1].cast<int>() : -1;
                // v29 appends staging counts to v28. The earlier staging branch appended them to v25.
                const bool has_v29_staging = extended_version == 29 && t.size() == 86;
                const bool has_v26_staging = extended_version == 26 && t.size() == 84;
                const bool has_eviction_fields = has_v29_staging || (extended_version == 28 && t.size() == 83)
                                                 || (extended_version == 27 && t.size() == 86)
                                                 || (extended_version == 26 && t.size() == 85);
                if (has_eviction_fields || has_v26_staging) {
                    t    = t[py::slice(0, 81, 1)].cast<py::tuple>();
                    t[1] = py::int_(25);
                }
                const py::tuple pool_weights_v25_state = t;
                const bool      has_v25_pool_weights_field =
                    t.size() == 81 && py::isinstance<py::int_>(t[1]) && t[1].cast<int>() == 25;
                if (has_v25_pool_weights_field) {
                    // Drop the tail per-pool weights; indices 0-79 become v24.
                    t    = t[py::slice(0, 80, 1)].cast<py::tuple>();
                    t[1] = py::int_(24);
                }
                const py::tuple reclaim_v24_state = t;
                const bool      has_v24_reclaim_field =
                    t.size() == 80 && py::isinstance<py::int_>(t[1]) && t[1].cast<int>() == 24;
                if (has_v24_reclaim_field) {
                    // Drop the tail reclaim flag; indices 0-78 become main's v23.
                    t    = t[py::slice(0, 79, 1)].cast<py::tuple>();
                    t[1] = py::int_(23);
                }
                const py::tuple merged_pool_state = t;
                const bool      has_merged_pool_fields =
                    t.size() == 74 && py::isinstance<py::int_>(t[1]) && t[1].cast<int>() == 11;
                if (has_merged_pool_fields) {
                    t    = t[py::slice(0, 72, 1)].cast<py::tuple>();
                    t[1] = py::int_(10);
                }
                const py::tuple pool_weights_state = t;
                const bool      has_pool_weights_field =
                    t.size() == 72 && py::isinstance<py::int_>(t[1]) && t[1].cast<int>() == 10;
                if (has_pool_weights_field) {
                    t    = t[py::slice(0, 71, 1)].cast<py::tuple>();
                    t[1] = py::int_(9);
                }
                const py::tuple reclaim_pool_state = t;
                const bool      has_reclaim_pool_fields =
                    t.size() == 73 && py::isinstance<py::int_>(t[1]) && t[1].cast<int>() == 10;
                if (has_reclaim_pool_fields) {
                    t    = t[py::slice(0, 71, 1)].cast<py::tuple>();
                    t[1] = py::int_(9);
                }
                const py::tuple reclaim_state = t;
                const bool      has_reclaim_field =
                    t.size() == 71 && py::isinstance<py::int_>(t[1]) && t[1].cast<int>() == 9;
                if (has_reclaim_field) {
                    t    = t[py::slice(0, 70, 1)].cast<py::tuple>();
                    t[1] = py::int_(8);
                }
                constexpr size_t kLegacyFieldCount               = 55;
                constexpr size_t kQueueConfigFieldCount          = 64;
                constexpr size_t kWriteSyncFieldCount            = 56;
                constexpr size_t kQueueConfigWriteSyncFieldCount = 65;
                constexpr size_t kPinnedHostFieldCount           = 64;
                constexpr size_t kReserveRemovedFieldCount       = 63;
                constexpr size_t kV6FieldCount                   = 62;
                // Tuple sizes for versions 7 through 23, including the tag and version.
                constexpr size_t kExtendedStateSizes[] = {
                    69, 70, 72, 78, 80, 84, 88, 89, 90, 91, 92, 94, 95, 96, 82, 80, 79};
                if (t.size() < 2 || !py::isinstance<py::str>(t[0]) || !py::isinstance<py::int_>(t[1])
                    || t[0].cast<std::string>() != "KVCacheConfig") {
                    throw std::runtime_error("invalid KVCacheConfig state");
                }

                const int  version = t[1].cast<int>();
                const bool valid_legacy_state =
                    version == 1 && (t.size() == kLegacyFieldCount + 2 || t.size() == kQueueConfigFieldCount + 2);
                const bool valid_write_sync_state = version == 2 && t.size() == kWriteSyncFieldCount + 2;
                const bool valid_queue_write_sync_state =
                    version == 3 && t.size() == kQueueConfigWriteSyncFieldCount + 2;
                const bool valid_pinned_host_state     = version == 4 && t.size() == kPinnedHostFieldCount + 2;
                const bool valid_reserve_removed_state = version == 5 && t.size() == kReserveRemovedFieldCount + 2;
                const bool valid_v6_state              = version == 6 && t.size() == kV6FieldCount + 2;
                const bool valid_extended_state =
                    version >= 7 && version <= 23 && t.size() == kExtendedStateSizes[version - 7];
                if (!valid_legacy_state && !valid_write_sync_state && !valid_queue_write_sync_state
                    && !valid_pinned_host_state && !valid_reserve_removed_state && !valid_v6_state
                    && !valid_extended_state) {
                    throw std::runtime_error("invalid KVCacheConfig state");
                }

                KVCacheConfig c;
                // The compact layout starts at version 21. Version 22 drops the abort ratios.
                const bool   compact_state       = version >= 21;
                const size_t retired_abort_slots = version == 21 ? 2 : 0;
                // Version 23 drops the fixed-pool placement flag from slot 53.
                const auto field = [&](size_t index) { return t[index - (version >= 23 && index > 53 ? 1 : 0)]; };
                if (version >= 11) {
                    c.memory_cache_swa_block_ratio  = field(compact_state ? 72 : 78).cast<double>();
                    c.dsv41_decoder_swa_pool_blocks = field(compact_state ? 73 : 79).cast<uint32_t>();
                }
                if (version >= 12) {
                    c.kvcm_task_timeout_ms                = field(compact_state ? 74 : 80).cast<int>();
                    c.kv_cache_event_snapshot_interval_ms = field(compact_state ? 75 : 83).cast<int>();
                }
                if (version >= 14) {
                    c.host_to_disk_timeout_ms = field(compact_state ? 76 : 88).cast<int64_t>();
                }
                if (version >= 17) {
                    c.host_cache_evict_max_pending_bytes =
                        field(compact_state ? 77 + retired_abort_slots : 91).cast<int64_t>();
                }
                if (version >= 19) {
                    c.block_tree_task_pool_size = field(compact_state ? 78 + retired_abort_slots : 94).cast<int>();
                }
                if (version >= 20) {
                    c.block_tree_frozen_force_release_timeout_ms =
                        field(compact_state ? 79 + retired_abort_slots : 95).cast<int64_t>();
                    if (c.block_tree_frozen_force_release_timeout_ms < 0
                        || c.block_tree_frozen_force_release_timeout_ms > std::numeric_limits<int>::max()) {
                        throw std::runtime_error(
                            "invalid KVCacheConfig frozen recovery timing: expected force release timeout in [0, INT_MAX]");
                    }
                }

                // Legacy indices include host pinning (removed in v4) and the absolute reserve (removed in v5).
                const auto value = [&](size_t index) {
                    return field(index + 2 - (version >= 4 && index > 18 ? 1 : 0)
                                 - (version >= 5 && index > 49 ? 1 : 0));
                };
                c.reuse_cache              = value(0).cast<bool>();
                c.multi_task_prompt        = value(1).cast<std::string>();
                c.multi_task_prompt_str    = value(2).cast<std::string>();
                c.multi_task_prompt_tokens = value(3).cast<std::map<std::string, std::vector<int>>>();
                c.reserve_block_ratio      = value(4).cast<int64_t>();
                c.memory_cache_size_mb     = value(6).cast<int64_t>();
                c.device_host_timeout_ms   = value(7).cast<int64_t>();
                if (version >= 9) {
                    c.reuse_cache_tail_blocks = t[10].cast<int>();
                    c.linear_pool_blocks      = field(70).cast<uint32_t>();
                    c.swa_pool_blocks         = field(71).cast<uint32_t>();
                    if (c.reuse_cache_tail_blocks <= 0 || c.linear_pool_blocks == 1 || c.swa_pool_blocks == 1
                        || c.linear_pool_blocks > static_cast<uint32_t>(std::numeric_limits<int>::max())
                        || c.swa_pool_blocks > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                        throw std::runtime_error("invalid KVCacheConfig tail or pool blocks");
                    }
                }
                c.fp8_kv_cache                                    = value(9).cast<int>();
                c.ssm_state_dtype                                 = value(10).cast<std::string>();
                c.kv_cache_mem_mb                                 = value(11).cast<int64_t>();
                c.seq_size_per_block                              = value(12).cast<int>();
                c.kernel_seq_size_per_block                       = value(13).cast<int>();
                c.test_block_num                                  = value(14).cast<int>();
                c.enable_device_cache                             = value(16).cast<bool>();
                c.enable_memory_cache                             = value(17).cast<bool>();
                c.enable_disk_cache                               = value(19).cast<bool>();
                c.enable_remote_cache                             = value(20).cast<bool>();
                c.disk_cache_paths                                = value(21).cast<std::string>();
                c.disk_cache_size_mb                              = value(22).cast<int64_t>();
                c.disk_cache_buffered_io                          = value(23).cast<bool>();
                c.disk_to_device_timeout_ms                       = value(24).cast<int64_t>();
                c.disk_cache_staging_block_count                  = value(25).cast<int64_t>();
                c.device_eviction_policy                          = value(26).cast<std::string>();
                c.memory_eviction_policy                          = value(27).cast<std::string>();
                c.disk_eviction_policy                            = value(28).cast<std::string>();
                c.kvcm_enable_vipserver                           = value(29).cast<bool>();
                c.kvcm_vipserver_domain                           = value(30).cast<std::string>();
                c.kvcm_server_address                             = value(31).cast<std::string>();
                c.kvcm_instance_group                             = value(32).cast<std::string>();
                c.kvcm_meta_channel_retry_time                    = value(33).cast<uint32_t>();
                c.kvcm_meta_channel_connection_timeout            = value(34).cast<uint32_t>();
                c.kvcm_meta_channel_call_timeout                  = value(35).cast<uint32_t>();
                c.kvcm_storage_thread_num                         = value(36).cast<uint32_t>();
                c.kvcm_storage_queue_size                         = value(37).cast<uint32_t>();
                c.kvcm_put_timeout_ms                             = value(38).cast<int>();
                c.kvcm_get_timeout_ms                             = value(39).cast<int>();
                c.kvcm_model_sdk_config                           = value(40).cast<std::string>();
                c.kvcm_model_user_data                            = value(41).cast<std::string>();
                c.kvcm_model_extra_info                           = value(42).cast<std::string>();
                c.kvcm_instance_id_salt                           = value(43).cast<std::string>();
                c.kvcm_asyncwrapper_thread_num                    = value(44).cast<size_t>();
                c.kvcm_asyncwrapper_queue_size                    = value(45).cast<size_t>();
                c.kvcm_get_broadcast_timeout                      = value(46).cast<int>();
                c.kvcm_put_broadcast_timeout                      = value(47).cast<int>();
                c.kvcm_client_config                              = value(48).cast<std::string>();
                c.memory_cache_max_descriptors_per_transfer_batch = value(50).cast<int64_t>();
                c.dsv4_fixed_pool_blocks                          = value(51).cast<uint32_t>();
                c.dsv4_hca_state_pool_blocks                      = value(52).cast<uint32_t>();
                c.block_tree_full_prefix_scan_interval_ms         = value(54).cast<int64_t>();
                if ((valid_legacy_state && t.size() == kQueueConfigFieldCount + 2) || valid_queue_write_sync_state
                    || valid_pinned_host_state || valid_reserve_removed_state || valid_v6_state
                    || valid_extended_state) {
                    c.block_tree_transfer_worker_count             = value(55).cast<int64_t>();
                    c.block_tree_business_queue_max_size           = value(56).cast<int64_t>();
                    c.block_tree_transfer_queue_max_size           = value(57).cast<int64_t>();
                    c.block_tree_device_evict_low_watermark_ratio  = value(58).cast<double>();
                    c.block_tree_device_evict_high_watermark_ratio = value(59).cast<double>();
                    c.block_tree_memory_evict_low_watermark_ratio  = value(60).cast<double>();
                    c.block_tree_memory_evict_high_watermark_ratio = value(61).cast<double>();
                    c.block_tree_disk_evict_low_watermark_ratio    = value(62).cast<double>();
                    c.block_tree_disk_evict_high_watermark_ratio   = value(63).cast<double>();
                }
                // Legacy write-sync fields are intentionally ignored.
                if (version >= 7) {
                    c.kv_cache_event_publisher_type   = field(64).cast<std::string>();
                    c.kv_cache_event_manager_endpoint = field(65).cast<std::string>();
                    c.kv_cache_event_instance_group   = field(66).cast<std::string>();
                    c.kv_cache_event_instance_id      = field(67).cast<std::string>();
                    c.kv_cache_event_host_ip_port     = field(68).cast<std::string>();
                }
                if (version >= 8) {
                    c.enable_crc = field(69).cast<bool>();
                }
                if (has_reclaim_field) {
                    c.enable_linear_cache_reclaim = reclaim_state[70].cast<bool>();
                }
                if (has_v24_reclaim_field) {
                    // v24 appended the reclaim flag at index 79 after main's v23 fields.
                    c.enable_linear_cache_reclaim = reclaim_v24_state[79].cast<bool>();
                }
                if (has_v25_pool_weights_field) {
                    // v25 appended the per-pool weights at index 80 after v24.
                    c.kv_cache_pool_block_weights = pool_weights_v25_state[80].cast<std::string>();
                }
                if (has_eviction_fields) {
                    c.block_tree_last_tier_evict_strategy  = extended_state[81].cast<std::string>();
                    c.device_cache_evict_max_pending_bytes = extended_state[82].cast<int64_t>();
                }
                if (has_v29_staging || has_v26_staging) {
                    const size_t offset = has_v29_staging ? 83 : 81;
                    c.disk_cache_full_staging_block_count   = extended_state[offset].cast<std::optional<int64_t>>();
                    c.disk_cache_swa_staging_block_count    = extended_state[offset + 1].cast<std::optional<int64_t>>();
                    c.disk_cache_linear_staging_block_count = extended_state[offset + 2].cast<std::optional<int64_t>>();
                }
                if (has_pool_weights_field) {
                    c.kv_cache_pool_block_weights = pool_weights_state[71].cast<std::string>();
                }
                if (has_merged_pool_fields) {
                    // Merged v11 state: our reclaim fields at 70/71, main's
                    // per-pool budgets at 72/73; reuse_cache_tail_blocks keeps
                    // its shared mid-tuple slot (index 10).
                    c.reuse_cache_tail_blocks     = merged_pool_state[10].cast<int>();
                    c.enable_linear_cache_reclaim = merged_pool_state[70].cast<bool>();
                    c.kv_cache_pool_block_weights = merged_pool_state[71].cast<std::string>();
                    c.linear_pool_blocks          = merged_pool_state[72].cast<uint32_t>();
                    c.swa_pool_blocks             = merged_pool_state[73].cast<uint32_t>();
                    if (c.reuse_cache_tail_blocks <= 0 || c.linear_pool_blocks == 1 || c.swa_pool_blocks == 1
                        || c.linear_pool_blocks > static_cast<uint32_t>(std::numeric_limits<int>::max())
                        || c.swa_pool_blocks > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                        throw std::runtime_error("invalid KVCacheConfig tail or pool blocks");
                    }
                }
                if (has_reclaim_pool_fields) {
                    // Merged v10 state: our reclaim at 70, main's per-pool
                    // budgets at 71/72; reuse_cache_tail_blocks keeps its
                    // shared mid-tuple slot (index 10).
                    c.reuse_cache_tail_blocks     = reclaim_pool_state[10].cast<int>();
                    c.enable_linear_cache_reclaim = reclaim_pool_state[70].cast<bool>();
                    c.linear_pool_blocks          = reclaim_pool_state[71].cast<uint32_t>();
                    c.swa_pool_blocks             = reclaim_pool_state[72].cast<uint32_t>();
                    if (c.reuse_cache_tail_blocks <= 0 || c.linear_pool_blocks == 1 || c.swa_pool_blocks == 1
                        || c.linear_pool_blocks > static_cast<uint32_t>(std::numeric_limits<int>::max())
                        || c.swa_pool_blocks > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                        throw std::runtime_error("invalid KVCacheConfig tail or pool blocks");
                    }
                }
                if (has_v30_offload || has_v29_offload) {
                    c.enable_sparse_kv_offload           = offload_fields[0].cast<bool>();
                    c.sparse_kv_offload_host_mb_per_rank = offload_fields[1].cast<int64_t>();
                    c.sparse_kv_offload_hot_rows         = offload_fields[2].cast<int64_t>();
                    if (c.sparse_kv_offload_hot_rows <= 0) {
                        throw std::runtime_error("sparse_kv_offload_hot_rows must be positive");
                    }
                    c.sparse_kv_offload_policy = offload_fields[3].cast<std::string>();
                    if (c.sparse_kv_offload_policy != "rr" && c.sparse_kv_offload_policy != "lru") {
                        throw std::runtime_error("sparse_kv_offload_policy must be rr or lru");
                    }
                }
                return c;
            }));

    // Register ProfilingDebugLoggingConfig
    py::class_<ProfilingDebugLoggingConfig>(m, "ProfilingDebugLoggingConfig")
        .def(py::init<>())
        .def_readwrite("ft_alog_conf_path", &ProfilingDebugLoggingConfig::ft_alog_conf_path)
        .def_readwrite("gen_timeline_sync", &ProfilingDebugLoggingConfig::gen_timeline_sync)
        .def_readwrite("timeline_start_step", &ProfilingDebugLoggingConfig::timeline_start_step)
        .def_readwrite("timeline_num_steps", &ProfilingDebugLoggingConfig::timeline_num_steps)
        .def_readwrite("timeline_trace_name", &ProfilingDebugLoggingConfig::timeline_trace_name)
        .def_readwrite("torch_cuda_profiler_dir", &ProfilingDebugLoggingConfig::torch_cuda_profiler_dir)
        .def_readwrite("log_file_backup_count", &ProfilingDebugLoggingConfig::log_file_backup_count)
        .def_readwrite("debug_load_server", &ProfilingDebugLoggingConfig::debug_load_server)
        .def_readwrite("hack_layer_num", &ProfilingDebugLoggingConfig::hack_layer_num)
        .def_readwrite("debug_start_fake_process", &ProfilingDebugLoggingConfig::debug_start_fake_process)
        .def_readwrite("enable_detail_log", &ProfilingDebugLoggingConfig::enable_detail_log)
        .def_readwrite("check_nan", &ProfilingDebugLoggingConfig::check_nan)
        .def_readwrite("enable_model_inputs_log", &ProfilingDebugLoggingConfig::enable_model_inputs_log)
        .def_readwrite("enable_batch_record", &ProfilingDebugLoggingConfig::enable_batch_record)
        .def_readwrite("record_queue_size", &ProfilingDebugLoggingConfig::record_queue_size)
        .def_readwrite("record_decode_sample_rate", &ProfilingDebugLoggingConfig::record_decode_sample_rate)
        .def("to_string", &ProfilingDebugLoggingConfig::to_string)
        .def(py::pickle(
            [](const ProfilingDebugLoggingConfig& self) {
                // The first three slots are reserved: trace_memory,
                // enable_device_perf and ft_core_dump_on_exception were
                // removed; literals keep the legacy pickle layout.
                return py::make_tuple(false,
                                      false,
                                      false,
                                      self.ft_alog_conf_path,
                                      self.gen_timeline_sync,
                                      self.timeline_start_step,
                                      self.timeline_num_steps,
                                      self.timeline_trace_name,
                                      self.torch_cuda_profiler_dir,
                                      self.log_file_backup_count,
                                      self.debug_load_server,
                                      self.hack_layer_num,
                                      self.debug_start_fake_process,
                                      self.enable_detail_log,
                                      self.check_nan,
                                      self.enable_model_inputs_log,
                                      self.enable_batch_record,
                                      self.record_queue_size,
                                      self.record_decode_sample_rate);
            },
            [](py::tuple t) {
                if (t.size() != 12 && t.size() != 13 && t.size() != 15 && t.size() != 16 && t.size() != 19
                    && t.size() != 20)
                    throw std::runtime_error("Invalid state!");

                ProfilingDebugLoggingConfig c;
                try {
                    // Slots 0-2 are legacy reserved slots (removed fields).
                    (void)t[0].cast<bool>();
                    (void)t[1].cast<bool>();
                    (void)t[2].cast<bool>();
                    c.ft_alog_conf_path = t[3].cast<std::string>();
                    c.gen_timeline_sync = t[4].cast<bool>();
                    if (t.size() == 12 || t.size() == 13) {
                        c.torch_cuda_profiler_dir  = t[5].cast<std::string>();
                        c.log_file_backup_count    = t[6].cast<int>();
                        c.debug_load_server        = t[7].cast<bool>();
                        c.hack_layer_num           = t[8].cast<int>();
                        c.debug_start_fake_process = t[9].cast<bool>();
                        c.enable_detail_log        = t[10].cast<bool>();
                        c.check_nan                = t[11].cast<bool>();
                        if (t.size() == 13) {
                            c.enable_model_inputs_log = t[12].cast<bool>();
                        }
                    } else {
                        c.timeline_start_step      = t[5].cast<int>();
                        c.timeline_num_steps       = t[6].cast<int>();
                        c.timeline_trace_name      = t[7].cast<std::string>();
                        c.torch_cuda_profiler_dir  = t[8].cast<std::string>();
                        c.log_file_backup_count    = t[9].cast<int>();
                        c.debug_load_server        = t[10].cast<bool>();
                        c.hack_layer_num           = t[11].cast<int>();
                        c.debug_start_fake_process = t[12].cast<bool>();
                        c.enable_detail_log        = t[13].cast<bool>();
                        c.check_nan                = t[14].cast<bool>();
                        if (t.size() >= 16) {
                            c.enable_model_inputs_log = t[15].cast<bool>();
                        }
                        if (t.size() >= 19) {
                            c.enable_batch_record       = t[16].cast<bool>();
                            c.record_queue_size         = t[17].cast<int64_t>();
                            c.record_decode_sample_rate = t[18].cast<double>();
                        }
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("ProfilingDebugLoggingConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register HWKernelConfig
    py::class_<HWKernelConfig>(m, "HWKernelConfig")
        .def(py::init<>())
        .def_property_readonly_static(
            "generation_prefill_cuda_graph_max_capture_tokens",
            [](py::object) { return HWKernelConfig::kGenerationPrefillCudaGraphMaxCaptureTokens; })
        .def_property_readonly_static(
            "generation_prefill_cuda_graph_max_capture_buckets",
            [](py::object) { return HWKernelConfig::kGenerationPrefillCudaGraphMaxCaptureBuckets; })
        .def_property_readonly_static("generation_prefill_cuda_graph_max_requests_limit",
                                      [](py::object) { return HWKernelConfig::kGenerationPrefillCudaGraphMaxRequests; })
        .def_readwrite("use_swizzleA", &HWKernelConfig::use_swizzleA)
        .def_readwrite("enable_cuda_graph", &HWKernelConfig::enable_cuda_graph)
        .def_readwrite("enable_dynamic_decode_backend", &HWKernelConfig::enable_dynamic_decode_backend)
        .def_readwrite("dyn_decode_gate_thresholds", &HWKernelConfig::dyn_decode_gate_thresholds)
        .def_readwrite("enable_cuda_graph_debug_mode", &HWKernelConfig::enable_cuda_graph_debug_mode)
        .def_readwrite("generation_prefill_cuda_graph_max_requests",
                       &HWKernelConfig::generation_prefill_cuda_graph_max_requests)
        .def_readwrite("generation_prefill_capture_token_buckets",
                       &HWKernelConfig::generation_prefill_capture_token_buckets)
        .def_readwrite("prefill_capture_seq_lens", &HWKernelConfig::prefill_capture_seq_lens)
        .def_readwrite("decode_capture_batch_sizes", &HWKernelConfig::decode_capture_batch_sizes)
        .def_readwrite("enable_decode_cascade_attention", &HWKernelConfig::enable_decode_cascade_attention)
        .def_readwrite("disable_dpc_random", &HWKernelConfig::disable_dpc_random)
        .def_readwrite("rocm_disable_custom_ag", &HWKernelConfig::rocm_disable_custom_ag)
        .def_readwrite("enable_fuse_kernels", &HWKernelConfig::enable_fuse_kernels)
        .def_readwrite("indexer_fused_topk", &HWKernelConfig::indexer_fused_topk)
        .def_readwrite("glm5_eh_fusion", &HWKernelConfig::glm5_eh_fusion)
        .def_readwrite("glm5_cmp_moe_dual_stream", &HWKernelConfig::glm5_cmp_moe_dual_stream)
        .def_readwrite("glm5_cp_defer_padded_scatter", &HWKernelConfig::glm5_cp_defer_padded_scatter)
        .def_readwrite("fused_router_pad", &HWKernelConfig::fused_router_pad)
        .def_readwrite("glm5_cp_opt", &HWKernelConfig::glm5_cp_opt)
        .def_readwrite("enable_glm5_cmp", &HWKernelConfig::enable_glm5_cmp)
        .def("to_string", &HWKernelConfig::to_string)
        .def(py::pickle(
            [](const HWKernelConfig& self) {
                return py::make_tuple(self.use_swizzleA,
                                      self.enable_cuda_graph,
                                      self.enable_cuda_graph_debug_mode,
                                      self.prefill_capture_seq_lens,
                                      self.decode_capture_batch_sizes,
                                      self.generation_prefill_cuda_graph_max_requests,
                                      self.generation_prefill_capture_token_buckets,
                                      self.enable_decode_cascade_attention,
                                      0,  // Reserved retired decode-capacity slot.
                                      self.enable_decode_cascade_attention,
                                      self.enable_dynamic_decode_backend,
                                      self.dyn_decode_gate_thresholds,
                                      self.enable_fuse_kernels,
                                      self.glm5_cp_opt,
                                      self.enable_glm5_cmp,
                                      self.indexer_fused_topk,
                                      self.glm5_eh_fusion,
                                      self.glm5_cmp_moe_dual_stream,
                                      self.fused_router_pad,
                                      self.glm5_cp_defer_padded_scatter);
            },
            [](py::tuple t) {
                if (t.size() != 5 && t.size() != 7 && t.size() != 8 && t.size() != 9 && t.size() != 10 && t.size() != 11
                    && t.size() != 12 && t.size() != 13 && t.size() != 15 && t.size() != 16 && t.size() != 19
                    && t.size() != 20)
                    throw std::runtime_error("Invalid state!");
                HWKernelConfig c;
                try {
                    c.use_swizzleA                 = t[0].cast<bool>();
                    c.enable_cuda_graph            = t[1].cast<bool>();
                    c.enable_cuda_graph_debug_mode = t[2].cast<bool>();
                    c.prefill_capture_seq_lens     = t[3].cast<std::vector<int>>();
                    c.decode_capture_batch_sizes   = t[4].cast<std::vector<int>>();
                    if (t.size() >= 7) {
                        c.generation_prefill_cuda_graph_max_requests = t[5].cast<int>();
                        c.generation_prefill_capture_token_buckets   = t[6].cast<std::vector<int>>();
                    }
                    if (t.size() >= 8) {
                        c.enable_decode_cascade_attention = t[7].cast<bool>();
                    }
                    // Sizes 9/10 carry the retired independent decode capacity
                    // at t[8] (ignored; capacity is derived from buckets); the
                    // 10-tuple additionally re-states the cascade flag at t[9].
                    if (t.size() >= 10) {
                        c.enable_decode_cascade_attention = t[9].cast<bool>();
                    }
                    // GLM5 emitted 11- and 13-tuples before dynamic decode
                    // landed on main, whose first emitted tuple has 12 fields.
                    if (t.size() == 11 || t.size() == 13) {
                        c.enable_fuse_kernels = t[10].cast<bool>();
                        if (t.size() == 13) {
                            c.glm5_cp_opt     = t[11].cast<bool>();
                            c.enable_glm5_cmp = t[12].cast<bool>();
                        }
                    } else if (t.size() == 12 || t.size() >= 15) {
                        c.enable_dynamic_decode_backend = t[10].cast<bool>();
                        c.dyn_decode_gate_thresholds    = t[11].cast<std::optional<std::string>>();
                        if (t.size() >= 15) {
                            c.enable_fuse_kernels = t[12].cast<bool>();
                            c.glm5_cp_opt         = t[13].cast<bool>();
                            c.enable_glm5_cmp     = t[14].cast<bool>();
                        }
                        if (t.size() == 20) {
                            c.glm5_cp_defer_padded_scatter = t[19].cast<bool>();
                        }
                        if (t.size() >= 19) {
                            c.glm5_eh_fusion = t[16].cast<bool>();
                            c.glm5_cmp_moe_dual_stream = t[17].cast<bool>();
                            c.fused_router_pad = t[18].cast<bool>();
                        }
                        if (t.size() >= 16) {
                            c.indexer_fused_topk = t[15].cast<bool>();
                        }
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("HWKernelConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register MoeConfig
    py::class_<MoeConfig>(m, "MoeConfig")
        .def(py::init<>())
        .def_readwrite("use_deepep_moe", &MoeConfig::use_deepep_moe)
        .def_readwrite("use_deepep_internode", &MoeConfig::use_deepep_internode)
        .def_readwrite("use_deepep_low_latency", &MoeConfig::use_deepep_low_latency)
        .def_readwrite("use_deepep_p2p_low_latency", &MoeConfig::use_deepep_p2p_low_latency)
        .def_readwrite("use_mori_ep", &MoeConfig::use_mori_ep)
        .def_readwrite("fake_balance_expert", &MoeConfig::fake_balance_expert)
        .def_readwrite("hack_moe_expert", &MoeConfig::hack_moe_expert)
        .def_readwrite("deep_ep_num_sm", &MoeConfig::deep_ep_num_sm)
        .def_readwrite("masked_max_token_num", &MoeConfig::masked_max_token_num)
        .def_readwrite("use_all_gather", &MoeConfig::use_all_gather)
        .def_readwrite("ll_num_max_token", &MoeConfig::ll_num_max_token)
        .def_readwrite("moe_strategy", &MoeConfig::moe_strategy)
        .def_readwrite("fp4_moe_op", &MoeConfig::fp4_moe_op)
        .def("to_string", &MoeConfig::to_string)
        .def(py::pickle(
            [](const MoeConfig& self) {
                return py::make_tuple(self.use_deepep_moe,
                                      self.use_deepep_internode,
                                      self.use_deepep_low_latency,
                                      self.use_deepep_p2p_low_latency,
                                      self.use_mori_ep,
                                      self.fake_balance_expert,
                                      self.hack_moe_expert,
                                      self.deep_ep_num_sm,
                                      self.masked_max_token_num,
                                      self.use_all_gather,
                                      self.ll_num_max_token,
                                      self.moe_strategy,
                                      self.fp4_moe_op);
            },
            [](py::tuple t) {
                if (t.size() != 12 && t.size() != 13)
                    throw std::runtime_error("Invalid state!");
                MoeConfig c;
                try {
                    c.use_deepep_moe             = t[0].cast<bool>();
                    c.use_deepep_internode       = t[1].cast<bool>();
                    c.use_deepep_low_latency     = t[2].cast<bool>();
                    c.use_deepep_p2p_low_latency = t[3].cast<bool>();
                    c.use_mori_ep                = t[4].cast<bool>();
                    c.fake_balance_expert        = t[5].cast<bool>();
                    c.hack_moe_expert            = t[6].cast<bool>();
                    c.deep_ep_num_sm             = t[7].cast<int>();
                    c.masked_max_token_num       = t[8].cast<int>();
                    c.use_all_gather             = t[9].cast<bool>();
                    c.ll_num_max_token           = t[10].cast<int>();
                    c.moe_strategy               = t[11].cast<std::string>();
                    if (t.size() == 13) {
                        c.fp4_moe_op = t[12].cast<std::string>();
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("MoeConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // HybridAttentionConfig
    py::enum_<HybridAttentionType>(m, "HybridAttentionType")
        .value("NONE", HybridAttentionType::NONE)
        .value("LINEAR", HybridAttentionType::LINEAR)
        .value("SLIDING_WINDOW", HybridAttentionType::SLIDING_WINDOW);

    pybind11::class_<HybridAttentionConfig>(m, "HybridAttentionConfig")
        .def(pybind11::init<>())
        .def(pybind11::init<bool, std::vector<HybridAttentionType>>(),
             pybind11::arg("enable_hybrid_attention"),
             pybind11::arg("hybrid_attention_types"))
        .def("to_string", &HybridAttentionConfig::to_string)
        .def_readwrite("enable_hybrid_attention", &HybridAttentionConfig::enable_hybrid_attention)
        .def_readwrite("hybrid_attention_types", &HybridAttentionConfig::hybrid_attention_types);

    // Register SpeculativeType enum
    py::enum_<SpeculativeType>(m, "SpeculativeType")
        .value("NONE", SP_TYPE_NONE)
        .value("VANILLA", SP_TYPE_VANILLA)
        .value("MTP", SP_TYPE_MTP)
        .value("EAGLE3", SP_TYPE_EAGLE3)
        .value("EAGLE", SP_TYPE_EAGLE)
        .value("DETERMINISTIC", SP_TYPE_DETERMINISTIC)
        .value("DSPARK", SP_TYPE_DSPARK)
        .value("DFLASH", SP_TYPE_DFLASH);

    // Register SpeculativeExecutionConfig
    py::class_<SpeculativeExecutionConfig>(m, "SpeculativeExecutionConfig")
        .def(py::init<>())
        .def_readwrite("model_type", &SpeculativeExecutionConfig::model_type)
        .def_property(
            "type",
            [](const SpeculativeExecutionConfig& self) { return self.type; },
            [](SpeculativeExecutionConfig& self, py::object value) {
                if (py::isinstance<py::str>(value)) {
                    self.type = SpeculativeExecutionConfig::from_string(value.cast<std::string>());
                } else if (py::isinstance<SpeculativeType>(value)) {
                    self.type = value.cast<SpeculativeType>();
                } else {
                    throw py::type_error("type must be a string or SpeculativeType enum");
                }
            })
        .def_readwrite("tree_decode_config", &SpeculativeExecutionConfig::tree_decode_config)
        .def_readwrite("gen_num_per_cycle", &SpeculativeExecutionConfig::gen_num_per_cycle)
        .def_readwrite("quantization", &SpeculativeExecutionConfig::quantization)
        .def_readwrite("checkpoint_path", &SpeculativeExecutionConfig::checkpoint_path)
        .def_readwrite("sp_dspark_mask_token_id", &SpeculativeExecutionConfig::sp_dspark_mask_token_id)
        .def_readwrite("sp_dspark_sample_from_anchor", &SpeculativeExecutionConfig::sp_dspark_sample_from_anchor)
        .def_readwrite("sp_dspark_confidence_mode", &SpeculativeExecutionConfig::sp_dspark_confidence_mode)
        .def_readwrite("sp_dspark_confidence_temperature", &SpeculativeExecutionConfig::sp_dspark_confidence_temperature)
        .def_readwrite("sp_dspark_verify_budget", &SpeculativeExecutionConfig::sp_dspark_verify_budget)
        .def_readwrite("sp_dspark_verify_mode", &SpeculativeExecutionConfig::sp_dspark_verify_mode)
        .def_readwrite("sp_dspark_verify_budget_mode", &SpeculativeExecutionConfig::sp_dspark_verify_budget_mode)
        .def("to_string", [](const SpeculativeExecutionConfig& self) { return self.to_string(); })
        .def(py::pickle(
            [](const SpeculativeExecutionConfig& self) {
                return py::make_tuple(self.model_type,
                                      SpeculativeExecutionConfig::to_string(self.type),
                                      self.tree_decode_config,
                                      self.gen_num_per_cycle,
                                      self.quantization,
                                      self.checkpoint_path,
                                      self.sp_dspark_mask_token_id,
                                      self.sp_dspark_sample_from_anchor,
                                      self.sp_dspark_confidence_mode,
                                      self.sp_dspark_confidence_temperature,
                                      self.sp_dspark_verify_budget,
                                      self.sp_dspark_verify_mode,
                                      self.sp_dspark_verify_budget_mode);
            },
            [](py::tuple t) {
                if (t.size() != 6 && t.size() != 7 && t.size() != 8 && t.size() != 13)
                    throw std::runtime_error("Invalid state!");
                SpeculativeExecutionConfig c;
                try {
                    c.model_type         = t[0].cast<std::string>();
                    c.type               = SpeculativeExecutionConfig::from_string(t[1].cast<std::string>());
                    c.tree_decode_config = t[2].cast<std::string>();
                    c.gen_num_per_cycle  = t[3].cast<int64_t>();
                    c.quantization       = t[4].cast<std::string>();
                    c.checkpoint_path    = t[5].cast<std::string>();
                    if (t.size() == 7) {
                        c.sp_dspark_mask_token_id = t[6].cast<int64_t>();
                    }
                    if (t.size() >= 8) {
                        c.sp_dspark_mask_token_id      = t[6].cast<int64_t>();
                        c.sp_dspark_sample_from_anchor = t[7].cast<bool>();
                    }
                    if (t.size() == 13) {
                        c.sp_dspark_confidence_mode = t[8].cast<std::string>();
                        c.sp_dspark_confidence_temperature = t[9].cast<double>();
                        c.sp_dspark_verify_budget = t[10].cast<int64_t>();
                        c.sp_dspark_verify_mode = t[11].cast<std::string>();
                        c.sp_dspark_verify_budget_mode = t[12].cast<std::string>();
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("SpeculativeExecutionConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register CacheStoreConfig
    py::class_<CacheStoreConfig>(m, "CacheStoreConfig")
        .def(py::init<>())
        .def_readwrite("cache_store_rdma_mode", &CacheStoreConfig::cache_store_rdma_mode)
        .def_readwrite("thread_count", &CacheStoreConfig::thread_count)
        .def_readwrite("rdma_connect_timeout_ms", &CacheStoreConfig::rdma_connect_timeout_ms)
        .def_readwrite("rdma_qp_count_per_connection", &CacheStoreConfig::rdma_qp_count_per_connection)
        .def_readwrite("rdma_io_thread_count", &CacheStoreConfig::rdma_io_thread_count)
        .def_readwrite("rdma_worker_thread_count", &CacheStoreConfig::rdma_worker_thread_count)
        .def_readwrite("messager_io_thread_count", &CacheStoreConfig::messager_io_thread_count)
        .def_readwrite("messager_worker_thread_count", &CacheStoreConfig::messager_worker_thread_count)
        .def_readwrite("rdma_max_block_pairs_per_connection", &CacheStoreConfig::rdma_max_block_pairs_per_connection)
        .def_readwrite("p2p_transfer_not_done_resource_hold_ms",
                       &CacheStoreConfig::p2p_transfer_not_done_resource_hold_ms)
        .def_readwrite("p2p_lease_query_timeout_ms", &CacheStoreConfig::p2p_lease_query_timeout_ms)
        .def_readwrite("p2p_cancel_broadcast_timeout_ms", &CacheStoreConfig::p2p_cancel_broadcast_timeout_ms)
        .def_readwrite("p2p_cancelled_keys_ttl_ms", &CacheStoreConfig::p2p_cancelled_keys_ttl_ms)
        .def_readwrite("cache_store_tcp_anet_rpc_thread_num", &CacheStoreConfig::cache_store_tcp_anet_rpc_thread_num)
        .def_readwrite("cache_store_tcp_anet_rpc_queue_num", &CacheStoreConfig::cache_store_tcp_anet_rpc_queue_num)
        .def_readwrite("cache_store_tcp_worker_queue_size", &CacheStoreConfig::cache_store_tcp_worker_queue_size)
        .def_readwrite("rdma_transfer_worker_thread_count", &CacheStoreConfig::rdma_transfer_worker_thread_count)
        .def_readwrite("rdma_transfer_worker_queue_size", &CacheStoreConfig::rdma_transfer_worker_queue_size)
        .def_readwrite("p2p_rdma_enable_h2d_copy", &CacheStoreConfig::p2p_rdma_enable_h2d_copy)
        .def_readwrite("p2p_rdma_staging_total_bytes", &CacheStoreConfig::p2p_rdma_staging_total_bytes)
        .def_readwrite("p2p_prefill_sender_thread_count", &CacheStoreConfig::p2p_prefill_sender_thread_count)
        .def_readwrite("p2p_prefill_sender_queue_size", &CacheStoreConfig::p2p_prefill_sender_queue_size)
        .def_readwrite("p2p_writeback_enable", &CacheStoreConfig::p2p_writeback_enable)
        .def_readwrite("p2p_writeback_require_device_prefix", &CacheStoreConfig::p2p_writeback_require_device_prefix)
        .def_readwrite("p2p_writeback_max_kv_ratio", &CacheStoreConfig::p2p_writeback_max_kv_ratio)
        .def("to_string", &CacheStoreConfig::to_string)
        .def(py::pickle(
            [](const CacheStoreConfig& self) {
                return py::make_tuple(self.cache_store_rdma_mode,
                                      self.thread_count,
                                      self.rdma_connect_timeout_ms,
                                      self.rdma_qp_count_per_connection,
                                      self.rdma_io_thread_count,
                                      self.rdma_worker_thread_count,
                                      self.messager_io_thread_count,
                                      self.messager_worker_thread_count,
                                      self.rdma_max_block_pairs_per_connection,
                                      self.p2p_transfer_not_done_resource_hold_ms,
                                      self.p2p_lease_query_timeout_ms,
                                      self.p2p_cancel_broadcast_timeout_ms,
                                      self.p2p_cancelled_keys_ttl_ms,
                                      self.cache_store_tcp_anet_rpc_thread_num,
                                      self.cache_store_tcp_anet_rpc_queue_num,
                                      self.cache_store_tcp_worker_queue_size,
                                      self.rdma_transfer_worker_thread_count,
                                      self.rdma_transfer_worker_queue_size,
                                      self.p2p_rdma_enable_h2d_copy,
                                      self.p2p_rdma_staging_total_bytes,
                                      self.p2p_prefill_sender_thread_count,
                                      self.p2p_prefill_sender_queue_size,
                                      self.p2p_writeback_enable,
                                      self.p2p_writeback_max_kv_ratio,
                                      self.p2p_writeback_require_device_prefix);
            },
            [](py::tuple t) {
                if (t.size() == 18) {
                    CacheStoreConfig c;
                    try {
                        c.cache_store_rdma_mode                        = t[0].cast<bool>();
                        c.thread_count                                 = t[1].cast<int>();
                        c.rdma_connect_timeout_ms                      = t[2].cast<int>();
                        c.rdma_qp_count_per_connection                 = t[3].cast<int>();
                        c.rdma_io_thread_count                         = t[4].cast<int>();
                        c.rdma_worker_thread_count                     = t[5].cast<int>();
                        c.messager_io_thread_count                     = t[6].cast<int>();
                        c.messager_worker_thread_count                 = t[7].cast<int>();
                        c.rdma_max_block_pairs_per_connection          = t[9].cast<int>();
                        c.p2p_transfer_not_done_resource_hold_ms       = t[12].cast<int64_t>();
                        c.p2p_cancel_broadcast_timeout_ms              = t[15].cast<int64_t>();
                        c.cache_store_tcp_anet_rpc_thread_num          = t[16].cast<int>();
                        c.cache_store_tcp_anet_rpc_queue_num           = t[17].cast<int>();
                    } catch (const std::exception& e) {
                        throw std::runtime_error(std::string("CacheStoreConfig unpickle error: ") + e.what());
                    }
                    return c;
                }
                // The 27-, 28-, and 29-field layouts append retired values.
                if (t.size() != 22 && t.size() != 25 && t.size() != 27 && t.size() != 28 && t.size() != 29) {
                    throw std::runtime_error("Invalid CacheStoreConfig state");
                }
                CacheStoreConfig c;
                c.cache_store_rdma_mode = t[0].cast<bool>();
                c.thread_count = t[1].cast<int>();
                c.rdma_connect_timeout_ms = t[2].cast<int>();
                c.rdma_qp_count_per_connection = t[3].cast<int>();
                c.rdma_io_thread_count = t[4].cast<int>();
                c.rdma_worker_thread_count = t[5].cast<int>();
                c.messager_io_thread_count = t[6].cast<int>();
                c.messager_worker_thread_count = t[7].cast<int>();
                c.rdma_max_block_pairs_per_connection = t[8].cast<int>();
                c.p2p_transfer_not_done_resource_hold_ms = t[9].cast<int64_t>();
                c.p2p_lease_query_timeout_ms = t[10].cast<int64_t>();
                c.p2p_cancel_broadcast_timeout_ms = t[11].cast<int64_t>();
                c.p2p_cancelled_keys_ttl_ms = t[12].cast<int64_t>();
                c.cache_store_tcp_anet_rpc_thread_num = t[13].cast<int>();
                c.cache_store_tcp_anet_rpc_queue_num = t[14].cast<int>();
                c.cache_store_tcp_worker_queue_size = t[15].cast<int>();
                c.rdma_transfer_worker_thread_count = t[16].cast<int>();
                c.rdma_transfer_worker_queue_size = t[17].cast<int>();
                c.p2p_rdma_enable_h2d_copy = t[18].cast<bool>();
                c.p2p_rdma_staging_total_bytes = t[19].cast<int64_t>();
                c.p2p_prefill_sender_thread_count = t[20].cast<int>();
                c.p2p_prefill_sender_queue_size = t[21].cast<int>();
                if (t.size() == 25) {
                    c.p2p_writeback_enable                = t[22].cast<bool>();
                    c.p2p_writeback_max_kv_ratio          = t[23].cast<double>();
                    c.p2p_writeback_require_device_prefix = t[24].cast<bool>();
                }
                return c;
            }));

    // Register MiscellaneousConfig
    py::class_<MiscellaneousConfig>(m, "MiscellaneousConfig")
        .def(py::init<>())
        .def_property(
            "aux_string",
            [](const MiscellaneousConfig& self) { return self.aux_string; },
            [](MiscellaneousConfig& self, const std::string& value) { self.aux_string = value; })
        .def("to_string", &MiscellaneousConfig::to_string)
        .def(py::pickle(
            // Slot 0 is reserved: disable_pdl (removed; PDL is now
            // unconditionally enabled on SM>=9) — literal keeps the
            // legacy pickle layout.
            [](const MiscellaneousConfig& self) { return py::make_tuple(true, self.aux_string); },
            [](py::tuple t) {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid state!");
                MiscellaneousConfig c;
                try {
                    (void)t[0].cast<bool>();  // reserved: removed disable_pdl
                    c.aux_string = t[1].cast<std::string>();
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("MiscellaneousConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register SpecialTokens
    py::class_<RoleSpecialTokens>(m, "RoleSpecialTokens")
        .def(py::init<>())
        .def_readwrite("token_ids", &RoleSpecialTokens::token_ids)
        .def_readwrite("eos_token_ids", &RoleSpecialTokens::eos_token_ids);

    py::class_<SpecialTokens>(m, "SpecialTokens")
        .def(py::init<>())
        .def_readwrite("bos_token_id", &SpecialTokens::bos_token_id)
        .def_readwrite("eos_token_id", &SpecialTokens::eos_token_id)
        .def_readwrite("pad_token_id", &SpecialTokens::pad_token_id)
        .def_readwrite("decoder_start_token_id", &SpecialTokens::decoder_start_token_id)
        .def_readwrite("user", &SpecialTokens::user)
        .def_readwrite("assistant", &SpecialTokens::assistant)
        .def_readwrite("system", &SpecialTokens::system)
        .def_readwrite("stop_words_id_list", &SpecialTokens::stop_words_id_list)
        .def_readwrite("stop_words_str_list", &SpecialTokens::stop_words_str_list);

    // Register QuantMethod enum
    py::enum_<QuantMethod>(m, "QuantMethod")
        .value("None", QuantMethod::None)
        .value("WeightOnlyPerCol", QuantMethod::WeightOnlyPerCol)
        .value("GptQ", QuantMethod::GptQ)
        .value("Awq", QuantMethod::Awq)
        .value("SmoothQuant", QuantMethod::SmoothQuant)
        .value("OmniQuant", QuantMethod::OmniQuant)
        .value("PerTensorQuant", QuantMethod::PerTensorQuant)
        .value("FP8Quant", QuantMethod::FP8Quant)
        .value("FP8PTPC", QuantMethod::FP8PTPC)
        .value("W4A8INT4PTPC", QuantMethod::W4A8INT4PTPC)
        .value("ModelOptFP4", QuantMethod::ModelOptFP4)
        .value("QuarkMXFP4", QuantMethod::QuarkMXFP4)
        .value("W8A8INT8PTPC", QuantMethod::W8A8INT8PTPC);

    // Register QuantAlgo
    py::class_<QuantAlgo>(m, "QuantAlgo")
        .def(py::init<>())
        .def(py::init<QuantMethod, int, int>(), py::arg("method"), py::arg("bits"), py::arg("group_size"))
        .def("isWeightOnlyPerCol", &QuantAlgo::isWeightOnlyPerCol)
        .def("isPerTensorQuant", &QuantAlgo::isPerTensorQuant)
        .def("isGptq", &QuantAlgo::isGptq)
        .def("isAwq", &QuantAlgo::isAwq)
        .def("isSmoothQuant", &QuantAlgo::isSmoothQuant)
        .def("isOmniQuant", &QuantAlgo::isOmniQuant)
        .def("isFp8", &QuantAlgo::isFp8)
        .def("isFp8PTPC", &QuantAlgo::isFp8PTPC)
        .def("isW4a8Int4PTPC", &QuantAlgo::isW4a8Int4PTPC)
        .def("isModelOptFP4", &QuantAlgo::isModelOptFP4)
        .def("isQuarkMXFP4", &QuantAlgo::isQuarkMXFP4)
        .def("isW8a8Int8PTPC", &QuantAlgo::isW8a8Int8PTPC)
        .def("isQuant", &QuantAlgo::isQuant)
        .def("isGroupwise", &QuantAlgo::isGroupwise)
        .def("getQuantMethod", &QuantAlgo::getQuantMethod)
        .def("getGroupSize", &QuantAlgo::getGroupSize)
        .def("getWeightBits", &QuantAlgo::getWeightBits)
        .def("getActivationBits", &QuantAlgo::getActivationBits)
        .def("setQuantAlgo", &QuantAlgo::setQuantAlgo);

    // Register NcclCommConfig (NCCL ip/ports; Python attribute names)
    py::class_<NcclCommConfig>(m, "NcclCommConfig")
        .def(py::init<>())
        .def(py::init([](const std::string& nccl_ip,
                         int64_t            tp_nccl_port,
                         int64_t            dp_tp_nccl_port,
                         int64_t            ffn_tp_nccl_port) {
                 NcclCommConfig c;
                 c.master_ip   = nccl_ip;
                 c.tp_port     = tp_nccl_port;
                 c.dp_tp_port  = dp_tp_nccl_port;
                 c.ffn_tp_port = ffn_tp_nccl_port;
                 return c;
             }),
             py::arg("nccl_ip")          = "",
             py::arg("tp_nccl_port")     = 0,
             py::arg("dp_tp_nccl_port")  = 0,
             py::arg("ffn_tp_nccl_port") = 0)
        .def_readwrite("nccl_ip", &NcclCommConfig::master_ip)
        .def_readwrite("tp_nccl_port", &NcclCommConfig::tp_port)
        .def_readwrite("dp_tp_nccl_port", &NcclCommConfig::dp_tp_port)
        .def_readwrite("ffn_tp_nccl_port", &NcclCommConfig::ffn_tp_port)
        .def("to_string", &NcclCommConfig::to_string);

    // Register ParallelismConfig
    py::class_<ParallelismConfig>(m, "ParallelismConfig")
        .def(py::init<>())
        .def_readwrite("tp_size", &ParallelismConfig::tp_size)
        .def_readwrite("ep_size", &ParallelismConfig::ep_size)
        .def_readwrite("dp_size", &ParallelismConfig::dp_size)
        .def_readwrite("pp_size", &ParallelismConfig::pp_size)
        .def_readwrite("world_size", &ParallelismConfig::world_size)
        .def_readwrite("world_rank", &ParallelismConfig::world_rank)
        .def_readwrite("local_world_size", &ParallelismConfig::local_world_size)
        .def_readwrite("local_rank", &ParallelismConfig::local_rank)
        .def_readwrite("tp_rank", &ParallelismConfig::tp_rank)
        .def_readwrite("ep_rank", &ParallelismConfig::ep_rank)
        .def_readwrite("dp_rank", &ParallelismConfig::dp_rank)
        .def_readwrite("pp_rank", &ParallelismConfig::pp_rank)
        .def_readwrite("ffn_tp_size", &ParallelismConfig::ffn_tp_size)
        .def_readwrite("ffn_tp_rank", &ParallelismConfig::ffn_tp_rank)
        .def_readwrite("use_ub_comm", &ParallelismConfig::use_ub_comm)
        .def_readwrite("role_type", &ParallelismConfig::role_type)
        .def_readwrite("prefill_cp_config", &ParallelismConfig::prefill_cp_config)
        .def_readwrite("pp_stage_layer_counts", &ParallelismConfig::pp_stage_layer_counts)
        .def("to_string", &ParallelismConfig::to_string)
        .def("get_attn_tp_size", &ParallelismConfig::get_attn_tp_size)
        .def("get_attn_tp_rank", &ParallelismConfig::get_attn_tp_rank)
        .def("get_ffn_tp_size", &ParallelismConfig::get_ffn_tp_size)
        .def("get_ffn_tp_rank", &ParallelismConfig::get_ffn_tp_rank)
        .def(py::pickle(
            [](const ParallelismConfig& self) {
                return py::make_tuple(self.tp_size,
                                      self.ep_size,
                                      self.dp_size,
                                      self.pp_size,
                                      self.world_size,
                                      self.world_rank,
                                      self.local_world_size,
                                      int64_t(1),  // reserved: removed ffn_sp_size
                                      self.tp_rank,
                                      self.ep_rank,
                                      self.dp_rank,
                                      self.ffn_tp_size,
                                      self.ffn_tp_rank,
                                      int64_t(0),  // reserved slot: removed ffn_disaggregate_config
                                      self.prefill_cp_config,
                                      self.use_ub_comm,
                                      self.role_type,
                                      self.pp_rank,
                                      self.pp_stage_layer_counts);
            },
            [](py::tuple t) {
                // Mainline states have 16/17 fields; PP appends rank and layer counts.
                if (t.size() != 16 && t.size() != 17 && t.size() != 19)
                    throw std::runtime_error("Invalid state!");
                ParallelismConfig c;
                try {
                    c.tp_size          = t[0].cast<int64_t>();
                    c.ep_size          = t[1].cast<int64_t>();
                    c.dp_size          = t[2].cast<int64_t>();
                    c.pp_size          = t[3].cast<int64_t>();
                    c.world_size       = t[4].cast<int64_t>();
                    c.world_rank       = t[5].cast<int64_t>();
                    c.local_world_size = t[6].cast<int64_t>();
                    (void)t[7].cast<int64_t>();  // reserved: removed ffn_sp_size
                    c.tp_rank     = t[8].cast<int64_t>();
                    c.ep_rank     = t[9].cast<int64_t>();
                    c.dp_rank     = t[10].cast<int64_t>();
                    c.ffn_tp_size = t[11].cast<int64_t>();
                    c.ffn_tp_rank = t[12].cast<int64_t>();
                    (void)t[13].cast<int64_t>();  // reserved slot: removed ffn_disaggregate_config
                    c.prefill_cp_config = t[14].cast<PrefillCPConfig>();
                    c.use_ub_comm       = t[15].cast<bool>();
                    if (t.size() >= 17) {
                        c.role_type = t[16].cast<RoleType>();
                    }
                    if (t.size() == 19) {
                        c.pp_rank               = t[17].cast<int64_t>();
                        c.pp_stage_layer_counts = t[18].cast<std::vector<int64_t>>();
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("ParallelismConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register BatchDecodeSchedulerConfig
    py::class_<BatchDecodeSchedulerConfig>(m, "BatchDecodeSchedulerConfig")
        .def(py::init<>())
        .def_readwrite("batch_decode_scheduler_batch_size",
                       &BatchDecodeSchedulerConfig::batch_decode_scheduler_batch_size)
        .def_readwrite("batch_decode_scheduler_warmup_type",
                       &BatchDecodeSchedulerConfig::batch_decode_scheduler_warmup_type)
        .def("to_string", &BatchDecodeSchedulerConfig::to_string)
        .def(py::pickle(
            [](const BatchDecodeSchedulerConfig& self) {
                return py::make_tuple(self.batch_decode_scheduler_batch_size, self.batch_decode_scheduler_warmup_type);
            },
            [](py::tuple t) {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid state!");
                BatchDecodeSchedulerConfig c;
                try {
                    c.batch_decode_scheduler_batch_size  = t[0].cast<int64_t>();
                    c.batch_decode_scheduler_warmup_type = t[1].cast<int64_t>();
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("BatchDecodeSchedulerConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register FIFOSchedulerConfig
    py::class_<FIFOSchedulerConfig>(m, "FIFOSchedulerConfig")
        .def(py::init<>())
        .def_readwrite("max_context_batch_size", &FIFOSchedulerConfig::max_context_batch_size)
        .def_readwrite("max_batch_tokens_size", &FIFOSchedulerConfig::max_batch_tokens_size)
        .def_readwrite("max_batch_kv_len", &FIFOSchedulerConfig::max_batch_kv_len)
        .def_readwrite("pdfusion_scheduler_mode", &FIFOSchedulerConfig::pdfusion_scheduler_mode)
        .def_readwrite("decode_prefill_ratio", &FIFOSchedulerConfig::decode_prefill_ratio)
        .def_readwrite("cp_force_single_prefill", &FIFOSchedulerConfig::cp_force_single_prefill)
        .def_readwrite("force_single_prefill", &FIFOSchedulerConfig::force_single_prefill)
        .def_readwrite("max_inited_kv_cache_streams", &FIFOSchedulerConfig::max_inited_kv_cache_streams)
        .def_readwrite("max_batch_tokens_without_cache", &FIFOSchedulerConfig::max_batch_tokens_without_cache)
        .def_readwrite("prefill_chunk_size", &FIFOSchedulerConfig::prefill_chunk_size)
        .def("to_string", &FIFOSchedulerConfig::to_string)
        .def(py::pickle(
            [](const FIFOSchedulerConfig& self) {
                return py::make_tuple(self.max_context_batch_size,
                                      self.max_batch_tokens_size,
                                      self.pdfusion_scheduler_mode,
                                      self.decode_prefill_ratio,
                                      self.cp_force_single_prefill,
                                      self.max_inited_kv_cache_streams,
                                      self.max_batch_tokens_without_cache,
                                      self.prefill_chunk_size,
                                      self.force_single_prefill,
                                      self.max_batch_kv_len);
            },
            [](py::tuple t) {
                // Main's nine-slot state ends in force_single_prefill (bool);
                // older KV-budget states end in max_batch_kv_len (int).
                if (t.size() != 2 && t.size() != 4 && t.size() != 6 && t.size() != 7 && t.size() != 8
                    && t.size() != 9 && t.size() != 10)
                    throw std::runtime_error("Invalid state!");
                FIFOSchedulerConfig c;
                try {
                    c.max_context_batch_size = t[0].cast<int64_t>();
                    c.max_batch_tokens_size  = t[1].cast<int64_t>();
                    if (t.size() >= 4) {
                        c.pdfusion_scheduler_mode = t[2].cast<std::string>();
                        c.decode_prefill_ratio    = t[3].cast<std::string>();
                    }
                    if (t.size() >= 6) {
                        c.cp_force_single_prefill     = t[4].cast<bool>();
                        c.max_inited_kv_cache_streams = t[5].cast<int64_t>();
                    }
                    if (t.size() >= 7) {
                        c.max_batch_tokens_without_cache = t[6].cast<int64_t>();
                    }
                    if (t.size() >= 8) {
                        c.prefill_chunk_size = t[7].cast<int64_t>();
                    }
                    if (t.size() >= 9) {
                        if (t.size() == 10 || py::isinstance<py::bool_>(t[8])) {
                            c.force_single_prefill = t[8].cast<bool>();
                        } else {
                            c.max_batch_kv_len = t[8].cast<int64_t>();
                        }
                    }
                    if (t.size() == 10) {
                        c.max_batch_kv_len = t[9].cast<int64_t>();
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("FIFOSchedulerConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register GrammarConfig
    py::class_<GrammarConfig>(m, "GrammarConfig")
        .def(py::init<>())
        .def_readwrite("constrained_json_disable_any_whitespace",
                       &GrammarConfig::constrained_json_disable_any_whitespace)
        .def_readwrite("terminate_without_stop_token", &GrammarConfig::terminate_without_stop_token)
        .def_readwrite("num_workers", &GrammarConfig::num_workers)
        .def_readwrite("compile_timeout_ms", &GrammarConfig::compile_timeout_ms)
        .def_readwrite("compile_concurrency", &GrammarConfig::compile_concurrency)
        .def_readwrite("compile_queue_size", &GrammarConfig::compile_queue_size)
        .def_readwrite("tokenizer_info_json", &GrammarConfig::tokenizer_info_json)
        .def_readwrite("compiler_cache_bytes", &GrammarConfig::compiler_cache_bytes)
        .def_readwrite("update_timeout_ms", &GrammarConfig::update_timeout_ms)
        .def("to_string", &GrammarConfig::to_string)
        .def("__repr__",
             [](const GrammarConfig& c) {
                 std::ostringstream oss;
                 oss << "GrammarConfig(constrained_json_disable_any_whitespace="
                     << c.constrained_json_disable_any_whitespace
                     << ", terminate_without_stop_token=" << c.terminate_without_stop_token
                     << ", num_workers=" << c.num_workers << ", compile_timeout_ms=" << c.compile_timeout_ms
                     << ", compile_concurrency=" << c.compile_concurrency
                     << ", compile_queue_size=" << c.compile_queue_size
                     << ", compiler_cache_bytes=" << c.compiler_cache_bytes
                     << ", update_timeout_ms=" << c.update_timeout_ms << ")";
                 return oss.str();
             })
        .def(py::pickle(
            [](const GrammarConfig& self) {
                return py::make_tuple(self.constrained_json_disable_any_whitespace,
                                      self.num_workers,
                                      self.tokenizer_info_json,
                                      self.compiler_cache_bytes,
                                      self.terminate_without_stop_token,
                                      self.compile_timeout_ms,
                                      self.compile_concurrency,
                                      self.compile_queue_size,
                                      self.update_timeout_ms);
            },
            [](py::tuple t) {
                if (t.size() != 5 && t.size() != 6 && t.size() != 8 && t.size() != 9)
                    throw std::runtime_error("Invalid state!");
                GrammarConfig c;
                try {
                    if (py::isinstance<py::str>(t[0])) {
                        // Legacy layout:
                        // (grammar_backend, disable_any_whitespace, num_workers, tokenizer_info_json,
                        //  override_stop_tokens). grammar_backend was removed; validate and discard it.
                        static_cast<void>(t[0].cast<std::string>());
                        c.constrained_json_disable_any_whitespace = t[1].cast<bool>();
                        c.num_workers                             = t[2].cast<int>();
                        c.tokenizer_info_json                     = t[3].cast<std::string>();
                        // override_stop_tokens was removed; validate and discard the legacy value.
                        static_cast<void>(t[4].cast<std::vector<int32_t>>());
                    } else {
                        c.constrained_json_disable_any_whitespace = t[0].cast<bool>();
                        c.num_workers                             = t[1].cast<int>();
                        c.tokenizer_info_json                     = t[2].cast<std::string>();
                        if (t.size() == 8 || t.size() == 9) {
                            // Compile controls follow the prior five-field state; update timeout was added last.
                            c.compiler_cache_bytes         = t[3].cast<int64_t>();
                            c.terminate_without_stop_token = t[4].cast<bool>();
                            c.compile_timeout_ms           = t[5].cast<int>();
                            c.compile_concurrency          = t[6].cast<int>();
                            c.compile_queue_size           = t[7].cast<int>();
                            if (t.size() == 9) {
                                c.update_timeout_ms = t[8].cast<int>();
                            }
                        } else if (t.size() == 6) {
                            // Previous layout:
                            // (disable_any_whitespace, num_workers, tokenizer_info_json, override_stop_tokens,
                            //  compiler_cache_bytes, terminate_without_stop_token).
                            static_cast<void>(t[3].cast<std::vector<int32_t>>());
                            c.compiler_cache_bytes         = t[4].cast<int64_t>();
                            c.terminate_without_stop_token = t[5].cast<bool>();
                        } else if (py::isinstance<py::int_>(t[3])) {
                            // Current layout:
                            // (disable_any_whitespace, num_workers, tokenizer_info_json,
                            //  compiler_cache_bytes, terminate_without_stop_token).
                            c.compiler_cache_bytes         = t[3].cast<int64_t>();
                            c.terminate_without_stop_token = t[4].cast<bool>();
                        } else {
                            // Older layout without terminate_without_stop_token:
                            // (disable_any_whitespace, num_workers, tokenizer_info_json,
                            //  override_stop_tokens, compiler_cache_bytes).
                            static_cast<void>(t[3].cast<std::vector<int32_t>>());
                            c.compiler_cache_bytes = t[4].cast<int64_t>();
                        }
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("GrammarConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register RuntimeConfig - only expose its own members, not sub-config members
    py::class_<RuntimeConfig> runtime_config(m, "RuntimeConfig");
    runtime_config.def(py::init<>())
        .def_readwrite("prefill_progress_slot", &RuntimeConfig::prefill_progress_slot)
        .def_readwrite("torch_cuda_pool_prealloc_mb", &RuntimeConfig::torch_cuda_pool_prealloc_mb)
        .def_readwrite("torch_cuda_pool_prealloc_safety_mb", &RuntimeConfig::torch_cuda_pool_prealloc_safety_mb)
        .def_readwrite("max_generate_batch_size", &RuntimeConfig::max_generate_batch_size)
        .def_readwrite("reserve_runtime_mem_mb", &RuntimeConfig::reserve_runtime_mem_mb)
        .def_readwrite("warm_up", &RuntimeConfig::warm_up)
        .def_readwrite("warm_up_with_loss", &RuntimeConfig::warm_up_with_loss)
        .def_readwrite("model_warm_up", &RuntimeConfig::model_warm_up)
        .def_readwrite("enable_linear_replay", &RuntimeConfig::enable_linear_replay)
        .def_readwrite("output_dispatcher_worker_count", &RuntimeConfig::output_dispatcher_worker_count)
        .def_readwrite("use_batch_decode_scheduler", &RuntimeConfig::use_batch_decode_scheduler)
        .def_readwrite("model_name", &RuntimeConfig::model_name)
        .def_readwrite("worker_grpc_addrs", &RuntimeConfig::worker_grpc_addrs)
        .def_readwrite("shutdown_worker_grpc_addrs", &RuntimeConfig::shutdown_worker_grpc_addrs)
        .def_readwrite("worker_addrs", &RuntimeConfig::worker_addrs)
        .def_readwrite("specify_gpu_arch", &RuntimeConfig::specify_gpu_arch)
        // Add sub-configs as properties that return references
        .def_property_readonly(
            "batch_decode_scheduler_config",
            [](RuntimeConfig& self) -> BatchDecodeSchedulerConfig& { return self.batch_decode_scheduler_config; },
            py::return_value_policy::reference_internal)
        .def_property_readonly(
            "fifo_scheduler_config",
            [](RuntimeConfig& self) -> FIFOSchedulerConfig& { return self.fifo_scheduler_config; },
            py::return_value_policy::reference_internal)
        .def("to_string", &RuntimeConfig::to_string)
        .def(py::pickle(
            [](const RuntimeConfig& self) {
                return py::make_tuple(self.max_generate_batch_size,
                                      16,  // Retired field: preserve the historical RuntimeConfig pickle slot.
                                      self.reserve_runtime_mem_mb,
                                      self.warm_up,
                                      self.warm_up_with_loss,
                                      self.use_batch_decode_scheduler,
                                      self.batch_decode_scheduler_config,
                                      self.fifo_scheduler_config,
                                      self.model_name,
                                      self.worker_grpc_addrs,
                                      self.worker_addrs,
                                      self.specify_gpu_arch,
                                      self.model_warm_up,
                                      self.output_dispatcher_worker_count,
                                      self.enable_linear_replay,
                                      self.shutdown_worker_grpc_addrs,
                                      self.torch_cuda_pool_prealloc_mb,
                                      self.torch_cuda_pool_prealloc_safety_mb);
            },
            [](py::tuple t) {
                if (t.size() < 12 || t.size() > 18)
                    throw std::runtime_error("Invalid state!");
                RuntimeConfig c;
                try {
                    c.max_generate_batch_size       = t[0].cast<int64_t>();
                    c.reserve_runtime_mem_mb        = t[2].cast<int64_t>();
                    c.warm_up                       = t[3].cast<bool>();
                    c.warm_up_with_loss             = t[4].cast<bool>();
                    c.use_batch_decode_scheduler    = t[5].cast<bool>();
                    c.batch_decode_scheduler_config = t[6].cast<BatchDecodeSchedulerConfig>();
                    c.fifo_scheduler_config         = t[7].cast<FIFOSchedulerConfig>();
                    c.model_name                    = t[8].cast<std::string>();
                    c.worker_grpc_addrs             = t[9].cast<std::vector<std::string>>();
                    c.worker_addrs                  = t[10].cast<std::vector<std::string>>();
                    c.specify_gpu_arch              = t[11].cast<std::string>();
                    if (t.size() >= 13) {
                        c.model_warm_up = t[12].cast<bool>();
                    }
                    if (t.size() >= 14) {
                        c.output_dispatcher_worker_count = t[13].cast<int>();
                    }
                    // The GLM5 branch stored pool sizes at slots 14/15 before they
                    // were appended to main's replay and shutdown-peer fields.
                    if ((t.size() == 16 || t.size() == 17) && py::isinstance<py::int_>(t[14])
                        && !py::isinstance<py::bool_>(t[14])) {
                        c.torch_cuda_pool_prealloc_mb        = t[14].cast<int64_t>();
                        c.torch_cuda_pool_prealloc_safety_mb = t[15].cast<int64_t>();
                        if (t.size() == 17) {
                            c.enable_linear_replay = t[16].cast<bool>();
                        }
                    } else if (t.size() >= 15) {
                        if (py::isinstance<py::bool_>(t[14])) {
                            c.enable_linear_replay = t[14].cast<bool>();
                        } else {
                            c.shutdown_worker_grpc_addrs = t[14].cast<std::vector<std::string>>();
                        }
                        if (t.size() >= 16) {
                            c.shutdown_worker_grpc_addrs = t[15].cast<std::vector<std::string>>();
                        }
                        if (t.size() >= 17) {
                            c.torch_cuda_pool_prealloc_mb = t[16].cast<int64_t>();
                        }
                        if (t.size() == 18) {
                            c.torch_cuda_pool_prealloc_safety_mb = t[17].cast<int64_t>();
                        }
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("RuntimeConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register DataType enum
    py::enum_<DataType>(m, "DataType")
        .value("TYPE_INVALID", DataType::TYPE_INVALID)
        .value("TYPE_BOOL", DataType::TYPE_BOOL)
        .value("TYPE_UINT8", DataType::TYPE_UINT8)
        .value("TYPE_UINT16", DataType::TYPE_UINT16)
        .value("TYPE_UINT32", DataType::TYPE_UINT32)
        .value("TYPE_UINT64", DataType::TYPE_UINT64)
        .value("TYPE_INT8", DataType::TYPE_INT8)
        .value("TYPE_INT16", DataType::TYPE_INT16)
        .value("TYPE_INT32", DataType::TYPE_INT32)
        .value("TYPE_INT64", DataType::TYPE_INT64)
        .value("TYPE_FP16", DataType::TYPE_FP16)
        .value("TYPE_FP32", DataType::TYPE_FP32)
        .value("TYPE_FP64", DataType::TYPE_FP64)
        .value("TYPE_BYTES", DataType::TYPE_BYTES)
        .value("TYPE_BF16", DataType::TYPE_BF16)
        .value("TYPE_FP8_E4M3", DataType::TYPE_FP8_E4M3)
        .value("TYPE_STR", DataType::TYPE_STR)
        .value("TYPE_VOID", DataType::TYPE_VOID)
        .value("TYPE_QINT8", DataType::TYPE_QINT8)
        .value("TYPE_INT4X2", DataType::TYPE_INT4X2)
        .value("TYPE_QINT4X2", DataType::TYPE_QINT4X2)
        .value("TYPE_QFP8_E4M3", DataType::TYPE_QFP8_E4M3);

    // LinearAttentionConfig
    pybind11::class_<LinearAttentionConfig>(m, "LinearAttentionConfig")
        .def(pybind11::init<int, int, int, int, int, DataType, DataType, bool>(),
             pybind11::arg("linear_conv_kernel_dim")         = 0,
             pybind11::arg("linear_key_head_dim")            = 0,
             pybind11::arg("linear_num_key_heads")           = 0,
             pybind11::arg("linear_num_value_heads")         = 0,
             pybind11::arg("linear_value_head_dim")          = 0,
             pybind11::arg("ssm_state_dtype")                = DataType::TYPE_BF16,
             pybind11::arg("conv_state_dtype")               = DataType::TYPE_BF16,
             pybind11::arg("supports_history_state_reclaim") = false)
        .def("to_string", &LinearAttentionConfig::to_string)
        .def_readwrite("linear_conv_kernel_dim", &LinearAttentionConfig::linear_conv_kernel_dim)
        .def_readwrite("linear_key_head_dim", &LinearAttentionConfig::linear_key_head_dim)
        .def_readwrite("linear_num_key_heads", &LinearAttentionConfig::linear_num_key_heads)
        .def_readwrite("linear_num_value_heads", &LinearAttentionConfig::linear_num_value_heads)
        .def_readwrite("linear_value_head_dim", &LinearAttentionConfig::linear_value_head_dim)
        .def_readwrite("ssm_state_dtype", &LinearAttentionConfig::ssm_state_dtype)
        .def_readwrite("conv_state_dtype", &LinearAttentionConfig::conv_state_dtype)
        .def_readwrite("supports_history_state_reclaim", &LinearAttentionConfig::supports_history_state_reclaim)
        .def_readwrite("replay_vector_gate", &LinearAttentionConfig::replay_vector_gate);

    // Register KvCacheDataType enum
    py::enum_<KvCacheDataType>(m, "KvCacheDataType")
        .value("BASE", KvCacheDataType::BASE)
        .value("FP8", KvCacheDataType::FP8);

    // Register RopeStyle enum
    py::enum_<RopeStyle>(m, "RopeStyle")
        .value("No", RopeStyle::No)
        .value("Base", RopeStyle::Base)
        .value("Glm2", RopeStyle::Glm2)
        .value("DynamicNTK", RopeStyle::DynamicNTK)
        .value("QwenDynamicNTK", RopeStyle::QwenDynamicNTK)
        .value("Yarn", RopeStyle::Yarn)
        .value("Llama3", RopeStyle::Llama3)
        .value("Mrope", RopeStyle::Mrope);

    // Register RopeConfig
    py::class_<RopeConfig>(m, "RopeConfig")
        .def(py::init<>())
        .def_property(
            "style",
            [](const RopeConfig& self) { return self.style; },
            [](RopeConfig& self, py::object value) {
                if (py::isinstance<RopeStyle>(value)) {
                    self.style = value.cast<RopeStyle>();
                } else if (py::isinstance<py::int_>(value)) {
                    self.style = static_cast<RopeStyle>(value.cast<int>());
                } else {
                    throw std::runtime_error("style must be RopeStyle enum or int");
                }
            },
            py::return_value_policy::reference_internal)
        .def_readwrite("dim", &RopeConfig::dim)
        .def_property(
            "base",
            [](const RopeConfig& self) { return self.base; },
            [](RopeConfig& self, py::object value) {
                if (py::isinstance<py::int_>(value)) {
                    self.base = value.cast<int>();
                } else if (py::isinstance<py::float_>(value)) {
                    self.base = static_cast<int>(value.cast<double>());
                } else {
                    throw std::runtime_error("base must be int or float");
                }
            })
        .def_readwrite("scale", &RopeConfig::scale)
        .def_readwrite("factor1", &RopeConfig::factor1)
        .def_readwrite("factor2", &RopeConfig::factor2)
        .def_readwrite("max_pos", &RopeConfig::max_pos)
        .def_readwrite("extrapolation_factor", &RopeConfig::extrapolation_factor)
        .def_readwrite("mscale", &RopeConfig::mscale)
        .def_readwrite("offset", &RopeConfig::offset)
        .def_readwrite("index_factor", &RopeConfig::index_factor)
        .def_readwrite("mrope_dim1", &RopeConfig::mrope_dim1)
        .def_readwrite("mrope_dim2", &RopeConfig::mrope_dim2)
        .def_readwrite("mrope_dim3", &RopeConfig::mrope_dim3)
        .def_readwrite("mrope_interleaved", &RopeConfig::mrope_interleaved)
        .def_readwrite("is_neox_style", &RopeConfig::is_neox_style)
        .def_readwrite("indexer_is_neox_style", &RopeConfig::indexer_is_neox_style);

    // Register RopeCache
    py::class_<RopeCache>(m, "RopeCache")
        .def(py::init<>())
        .def_readwrite("used", &RopeCache::used)
        .def_readwrite("dim", &RopeCache::dim)
        .def_readwrite("base", &RopeCache::base)
        .def_readwrite("data", &RopeCache::data);

    // Register RopeCache functions
    m.def("get_rope_cache",
          &getRopeCache,
          "Get RoPE cache tensor for given config and max position embeddings",
          py::arg("rope_config"),
          py::arg("max_position_embeddings"),
          py::arg("interleave"));

    m.def("get_rope_cache_once",
          &getRopeCacheOnce,
          "Get RoPE cache object once (singleton pattern)",
          py::arg("rope_config"),
          py::arg("max_position_embeddings"),
          py::arg("is_cuda")    = true,
          py::arg("interleave") = true);

    m.def("check_rope_cache",
          &checkRopeCache,
          "Check if RoPE cache matches the given config",
          py::arg("rope_config"),
          py::arg("rope_cache"));

    // Register AttentionConfigs
    py::class_<AttentionConfigs>(m, "AttentionConfigs")
        .def(py::init<>())
        .def_readwrite("head_num", &AttentionConfigs::head_num)
        .def_readwrite("kv_head_num", &AttentionConfigs::kv_head_num)
        .def_readwrite("size_per_head", &AttentionConfigs::size_per_head)
        .def_readwrite("rope_config", &AttentionConfigs::rope_config)
        .def_readwrite("tokens_per_block", &AttentionConfigs::tokens_per_block)
        .def_readwrite("kernel_tokens_per_block", &AttentionConfigs::kernel_tokens_per_block)
        .def_readwrite("q_scaling", &AttentionConfigs::q_scaling)
        .def_readwrite("fuse_qkv_add_bias", &AttentionConfigs::fuse_qkv_add_bias)
        .def_readwrite("use_logn_attn", &AttentionConfigs::use_logn_attn)
        .def_readwrite("is_causal", &AttentionConfigs::is_causal)
        .def_readwrite("use_mla", &AttentionConfigs::use_mla)
        .def_readwrite("q_lora_rank", &AttentionConfigs::q_lora_rank)
        .def_readwrite("kv_lora_rank", &AttentionConfigs::kv_lora_rank)
        .def_readwrite("nope_head_dim", &AttentionConfigs::nope_head_dim)
        .def_readwrite("rope_head_dim", &AttentionConfigs::rope_head_dim)
        .def_readwrite("v_head_dim", &AttentionConfigs::v_head_dim)
        .def_readwrite("softmax_extra_scale", &AttentionConfigs::softmax_extra_scale)
        .def_readwrite("kv_cache_dtype", &AttentionConfigs::kv_cache_dtype)
        .def_readwrite("need_rope_kv_cache", &AttentionConfigs::need_rope_kv_cache)
        .def_readwrite("is_sparse", &AttentionConfigs::is_sparse)
        .def_readwrite("use_sparse_gqa_fmha", &AttentionConfigs::use_sparse_gqa_fmha)
        .def_readwrite("indexer_head_dim", &AttentionConfigs::indexer_head_dim)
        .def_readwrite("indexer_head_num", &AttentionConfigs::indexer_head_num)
        .def_readwrite("indexer_topk", &AttentionConfigs::indexer_topk)
        .def_readwrite("dtype", &AttentionConfigs::dtype)
        .def_readwrite("max_seq_len", &AttentionConfigs::max_seq_len)
        .def_readwrite("gen_num_per_cycle", &AttentionConfigs::gen_num_per_cycle)
        // DeepSeek-V4 fields
        .def_readwrite("v41_kv_source_layer_ids", &AttentionConfigs::v41_kv_source_layer_ids)
        .def_readwrite("layer_compress_ratios", &AttentionConfigs::layer_compress_ratios)
        .def_readwrite("o_groups", &AttentionConfigs::o_groups)
        .def_readwrite("o_lora_rank", &AttentionConfigs::o_lora_rank)
        .def_readwrite("sliding_window", &AttentionConfigs::sliding_window)
        .def_readwrite("compress_rope_theta", &AttentionConfigs::compress_rope_theta);

    py::class_<EPLBConfig>(m, "EPLBConfig")
        .def(py::init<>())
        .def_readwrite("eplb_update_time", &EPLBConfig::eplb_update_time)
        .def_property(
            "eplb_mode",
            [](const EPLBConfig& self) { return self.eplb_mode; },
            [](EPLBConfig& self, py::object value) {
                if (py::isinstance<py::str>(value)) {
                    self.eplb_mode = EPLBConfig::from_string(value.cast<std::string>());
                } else if (py::isinstance<EplbMode>(value)) {
                    self.eplb_mode = value.cast<EplbMode>();
                } else {
                    throw py::type_error("eplb_mode must be a string or EplbMode enum");
                }
            })
        .def_readwrite("redundant_expert", &EPLBConfig::redundant_expert)
        .def_readwrite("eplb_stats_window_size", &EPLBConfig::eplb_stats_window_size)
        .def_readwrite("eplb_rearrange_after_prefill", &EPLBConfig::eplb_rearrange_after_prefill)
        .def_readwrite("eplb_rearrange_p2p_groups", &EPLBConfig::eplb_rearrange_p2p_groups)
        .def_readwrite("eplb_metrics_report_interval", &EPLBConfig::eplb_metrics_report_interval)
        .def_readwrite("eplb_metrics_snapshot_max_files", &EPLBConfig::eplb_metrics_snapshot_max_files)
        .def("enable_eplb", &EPLBConfig::enable_eplb, "Get enable_eplb status")
        .def("phy_exp_num", &EPLBConfig::phy_exp_num, py::arg("expert_num"), "Get physical expert number")
        .def(py::pickle(
            [](const EPLBConfig& self) {
                return py::make_tuple(2,
                                      py::make_tuple(self.eplb_update_time,
                                                     EPLBConfig::to_string(self.eplb_mode),
                                                     self.redundant_expert,
                                                     self.eplb_stats_window_size,
                                                     self.eplb_rearrange_after_prefill,
                                                     self.eplb_rearrange_p2p_groups,
                                                     self.eplb_metrics_report_interval,
                                                     self.eplb_metrics_snapshot_max_files));
            },
            [](py::tuple t) {
                EPLBConfig c;
                try {
                    py::tuple fields;
                    if (t.size() == 9 || t.size() == 11) {
                        // Legacy unversioned state: ignore retired layer-selection and control settings.
                        fields = py::make_tuple(t[0],
                                                t[1],
                                                t[2],
                                                t[5],
                                                false,
                                                1,
                                                t.size() == 11 ? t[9].cast<int>() : 0,
                                                t.size() == 11 ? t[10].cast<int>() : 0);
                    } else if (t.size() == 10 && t[0].cast<int>() == 1) {
                        // Version 1 retained the control interval at index 5.
                        fields = py::make_tuple(t[1], t[2], t[3], t[4], t[6], t[7], t[8], t[9]);
                    } else if (t.size() == 2 && t[0].cast<int>() == 2) {
                        fields = t[1].cast<py::tuple>();
                    } else {
                        throw std::runtime_error("Invalid EPLBConfig pickle state");
                    }
                    if (fields.size() != 8) {
                        throw std::runtime_error("Invalid EPLBConfig pickle state");
                    }
                    c.eplb_update_time = fields[0].cast<int64_t>();
                    if (py::isinstance<py::str>(fields[1])) {
                        c.eplb_mode = EPLBConfig::from_string(fields[1].cast<std::string>());
                    } else {
                        c.eplb_mode = fields[1].cast<EplbMode>();
                    }
                    c.redundant_expert                = fields[2].cast<int64_t>();
                    c.eplb_stats_window_size          = fields[3].cast<int64_t>();
                    c.eplb_rearrange_after_prefill    = fields[4].cast<bool>();
                    c.eplb_rearrange_p2p_groups       = fields[5].cast<int>();
                    c.eplb_metrics_report_interval    = fields[6].cast<int>();
                    c.eplb_metrics_snapshot_max_files = fields[7].cast<int>();
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("EPLBConfig unpickle error: ") + e.what());
                }
                return c;
            }));

    // Register MMModelConfig
    py::class_<MMModelConfig>(m, "MMModelConfig")
        .def(py::init<>())
        .def_readwrite("mm_padding_size", &MMModelConfig::mm_padding_size)
        .def_readwrite("is_multimodal", &MMModelConfig::is_multimodal)
        .def_readwrite("mm_sep_tokens", &MMModelConfig::mm_sep_tokens)
        .def_readwrite("include_sep_tokens", &MMModelConfig::include_sep_tokens)
        .def_readwrite("mm_position_ids_style", &MMModelConfig::mm_position_ids_style)
        .def_readwrite("hash_embedding_features", &MMModelConfig::hash_embedding_features);

    py::class_<CacheReusePolicyDesc>(m, "CacheReusePolicyDesc")
        .def(py::init<>())
        .def_readwrite("enable_prefix_reuse", &CacheReusePolicyDesc::enable_prefix_reuse)
        .def(py::pickle([](const CacheReusePolicyDesc& self) { return py::make_tuple(self.enable_prefix_reuse); },
                        [](py::tuple t) {
                            CacheReusePolicyDesc c;
                            if (t.size() != 1)
                                throw std::runtime_error("Invalid CacheReusePolicyDesc state!");
                            c.enable_prefix_reuse = t[0].cast<std::optional<bool>>();
                            return c;
                        }));

    py::class_<CacheCapacityPolicyDesc>(m, "CacheCapacityPolicyDesc")
        .def(py::init<>())
        .def_readwrite("reservable", &CacheCapacityPolicyDesc::reservable)
        .def_readwrite("explicit_block_num", &CacheCapacityPolicyDesc::explicit_block_num)
        .def_readwrite("charge_to_paged_budget", &CacheCapacityPolicyDesc::charge_to_paged_budget)
        .def(py::pickle(
            [](const CacheCapacityPolicyDesc& self) {
                return py::make_tuple(self.reservable, self.explicit_block_num, self.charge_to_paged_budget);
            },
            [](py::tuple t) {
                CacheCapacityPolicyDesc c;
                if (t.size() != 3)
                    throw std::runtime_error("Invalid CacheCapacityPolicyDesc state!");
                c.reservable             = t[0].cast<std::optional<bool>>();
                c.explicit_block_num     = t[1].cast<std::optional<uint32_t>>();
                c.charge_to_paged_budget = t[2].cast<std::optional<bool>>();
                return c;
            }));

    py::class_<CacheMemoryPolicyDesc>(m, "CacheMemoryPolicyDesc")
        .def(py::init<>())
        .def_readwrite("placement", &CacheMemoryPolicyDesc::placement)
        .def(py::pickle([](const CacheMemoryPolicyDesc& self) { return py::make_tuple(self.placement); },
                        [](py::tuple t) {
                            CacheMemoryPolicyDesc c;
                            if (t.size() != 1)
                                throw std::runtime_error("Invalid CacheMemoryPolicyDesc state!");
                            c.placement = t[0].cast<std::optional<CacheMemoryPlacement>>();
                            return c;
                        }));

    py::class_<CacheTailPolicyDesc>(m, "CacheTailPolicyDesc")
        .def(py::init<>())
        .def_readwrite("active_tail_blocks", &CacheTailPolicyDesc::active_tail_blocks)
        .def_readwrite("validate_tail_blocks", &CacheTailPolicyDesc::validate_tail_blocks)
        .def(py::pickle(
            [](const CacheTailPolicyDesc& self) {
                return py::make_tuple(self.active_tail_blocks, self.validate_tail_blocks);
            },
            [](py::tuple t) {
                CacheTailPolicyDesc c;
                if (t.size() != 2)
                    throw std::runtime_error("Invalid CacheTailPolicyDesc state!");
                c.active_tail_blocks   = t[0].cast<std::optional<uint32_t>>();
                c.validate_tail_blocks = t[1].cast<std::optional<bool>>();
                return c;
            }));

    py::class_<CacheCpPolicyDesc>(m, "CacheCpPolicyDesc")
        .def(py::init<>())
        .def_readwrite("mapping", &CacheCpPolicyDesc::mapping)
        .def_readwrite("slice", &CacheCpPolicyDesc::slice)
        .def_readwrite("scale_seq_size", &CacheCpPolicyDesc::scale_seq_size)
        .def_readwrite("align_payload", &CacheCpPolicyDesc::align_payload)
        .def_readwrite("prefill_slice_layout", &CacheCpPolicyDesc::prefill_slice_layout)
        .def(py::pickle(
            [](const CacheCpPolicyDesc& self) {
                return py::make_tuple(
                    self.mapping, self.slice, self.scale_seq_size, self.align_payload, self.prefill_slice_layout);
            },
            [](py::tuple t) {
                CacheCpPolicyDesc c;
                if (t.size() != 5)
                    throw std::runtime_error("Invalid CacheCpPolicyDesc state!");
                c.mapping              = t[0].cast<std::optional<CpBlockMappingMode>>();
                c.slice                = t[1].cast<std::optional<CpBlockSliceMode>>();
                c.scale_seq_size       = t[2].cast<std::optional<bool>>();
                c.align_payload        = t[3].cast<std::optional<bool>>();
                c.prefill_slice_layout = t[4].cast<std::optional<CpPrefillSliceLayout>>();
                return c;
            }));

    py::class_<CacheOffloadPolicy>(m, "CacheOffloadPolicy")
        .def(py::init<>())
        .def_readwrite("enabled", &CacheOffloadPolicy::enabled)
        .def_readwrite("max_selected_rows", &CacheOffloadPolicy::max_selected_rows)
        .def_readwrite("max_requests", &CacheOffloadPolicy::max_requests)
        .def_readwrite("eviction_policy", &CacheOffloadPolicy::eviction_policy)
        .def_readwrite("runtime_group", &CacheOffloadPolicy::runtime_group)
        .def(py::pickle(
            [](const CacheOffloadPolicy& self) {
                return py::make_tuple(
                    self.enabled, self.max_selected_rows, self.max_requests, self.eviction_policy, self.runtime_group);
            },
            [](py::tuple t) {
                if (t.size() != 5) {
                    throw std::runtime_error("Invalid CacheOffloadPolicy state!");
                }
                return CacheOffloadPolicy{t[0].cast<bool>(),
                                          t[1].cast<uint32_t>(),
                                          t[2].cast<uint32_t>(),
                                          t[3].cast<std::string>(),
                                          t[4].cast<std::optional<uint32_t>>()};
            }));

    py::class_<KVCacheSpecDesc>(m, "KVCacheSpecDesc")
        .def(py::init<>())
        .def_readwrite("tag", &KVCacheSpecDesc::tag)
        .def_readwrite("cache_type", &KVCacheSpecDesc::cache_type)
        .def_readwrite("dtype", &KVCacheSpecDesc::dtype)
        .def_readwrite("is_state_cache", &KVCacheSpecDesc::is_state_cache)
        .def_readwrite("tp_transfer_mode", &KVCacheSpecDesc::tp_transfer_mode)
        .def_readwrite("entry_elems", &KVCacheSpecDesc::entry_elems)
        .def_readwrite("entry_dtype", &KVCacheSpecDesc::entry_dtype)
        .def_readwrite("entry_count_mode", &KVCacheSpecDesc::entry_count_mode)
        .def_readwrite("explicit_entry_count", &KVCacheSpecDesc::explicit_entry_count)
        .def_readwrite("compression_ratio", &KVCacheSpecDesc::compression_ratio)
        .def_readwrite("state_ring_overlap", &KVCacheSpecDesc::state_ring_overlap)
        .def_readwrite("state_ring_include_gen_num_per_cycle", &KVCacheSpecDesc::state_ring_include_gen_num_per_cycle)
        .def_readwrite("block_stride_bytes_override", &KVCacheSpecDesc::block_stride_bytes_override)
        .def_readwrite("block_stride_bytes_alignment", &KVCacheSpecDesc::block_stride_bytes_alignment)
        .def_readwrite("block_stride_alignment_min_entries", &KVCacheSpecDesc::block_stride_alignment_min_entries)
        .def_readwrite("group_type", &KVCacheSpecDesc::group_type)
        .def_readwrite("reuse", &KVCacheSpecDesc::reuse)
        .def_readwrite("capacity", &KVCacheSpecDesc::capacity)
        .def_readwrite("memory", &KVCacheSpecDesc::memory)
        .def_readwrite("tail", &KVCacheSpecDesc::tail)
        .def_readwrite("cp", &KVCacheSpecDesc::cp)
        .def_readwrite("offload", &KVCacheSpecDesc::offload)
        .def(py::pickle(
            [](const KVCacheSpecDesc& self) {
                return py::make_tuple(self.tag,
                                      self.cache_type,
                                      self.dtype,
                                      self.is_state_cache,
                                      self.entry_elems,
                                      self.entry_dtype,
                                      self.entry_count_mode,
                                      self.explicit_entry_count,
                                      self.compression_ratio,
                                      self.state_ring_overlap,
                                      self.state_ring_include_gen_num_per_cycle,
                                      self.block_stride_bytes_override,
                                      self.block_stride_bytes_alignment,
                                      self.block_stride_alignment_min_entries,
                                      self.group_type,
                                      self.reuse,
                                      self.capacity,
                                      self.memory,
                                      self.tail,
                                      self.cp,
                                      self.tp_transfer_mode,
                                      self.offload);
            },
            [](py::tuple t) {
                KVCacheSpecDesc c;
                if (t.size() != 20 && t.size() != 21 && t.size() != 22)
                    throw std::runtime_error("Invalid KVCacheSpecDesc state!");
                c.tag                                  = t[0].cast<std::string>();
                c.cache_type                           = t[1].cast<KVCacheSpecType>();
                c.dtype                                = t[2].cast<DataType>();
                c.is_state_cache                       = t[3].cast<bool>();
                c.entry_elems                          = t[4].cast<uint32_t>();
                c.entry_dtype                          = t[5].cast<DataType>();
                c.entry_count_mode                     = t[6].cast<OpaqueBlockEntryCountMode>();
                c.explicit_entry_count                 = t[7].cast<uint32_t>();
                c.compression_ratio                    = t[8].cast<uint32_t>();
                c.state_ring_overlap                   = t[9].cast<uint32_t>();
                c.state_ring_include_gen_num_per_cycle = t[10].cast<bool>();
                c.block_stride_bytes_override          = t[11].cast<size_t>();
                c.block_stride_bytes_alignment         = t[12].cast<size_t>();
                c.block_stride_alignment_min_entries   = t[13].cast<uint32_t>();
                c.group_type                           = t[14].cast<std::optional<CacheGroupType>>();
                c.reuse                                = t[15].cast<std::optional<CacheReusePolicyDesc>>();
                c.capacity                             = t[16].cast<std::optional<CacheCapacityPolicyDesc>>();
                c.memory                               = t[17].cast<std::optional<CacheMemoryPolicyDesc>>();
                c.tail                                 = t[18].cast<std::optional<CacheTailPolicyDesc>>();
                c.cp                                   = t[19].cast<std::optional<CacheCpPolicyDesc>>();
                if (t.size() >= 21) {
                    c.tp_transfer_mode = t[20].cast<TpCacheTransferMode>();
                }
                if (t.size() == 22) {
                    c.offload = t[21].cast<std::optional<CacheOffloadPolicy>>();
                }
                return c;
            }));

    // Register ModelConfig
    py::class_<ModelConfig>(m, "ModelConfig")
        .def(py::init<>())
        .def_readwrite("num_layers", &ModelConfig::num_layers)
        .def_readwrite("max_seq_len", &ModelConfig::max_seq_len)
        .def_readwrite("gen_num_per_cycle", &ModelConfig::gen_num_per_cycle)
        .def_readwrite("vocab_size", &ModelConfig::vocab_size)
        .def_readwrite("output_vocab_ids", &ModelConfig::output_vocab_ids)
        .def_readwrite("output_vocab_padded_size", &ModelConfig::output_vocab_padded_size)
        .def_readwrite("hidden_size", &ModelConfig::hidden_size)
        .def_readwrite("hidden_state_capture_layer_ids", &ModelConfig::hidden_state_capture_layer_ids)
        .def_readwrite("hidden_state_capture_dtype", &ModelConfig::hidden_state_capture_dtype)
        .def_readwrite("hidden_state_capture_max_inflight_samples",
                       &ModelConfig::hidden_state_capture_max_inflight_samples)
        .def_readwrite("hidden_state_capture_max_inflight_bytes", &ModelConfig::hidden_state_capture_max_inflight_bytes)
        .def_readwrite("hidden_state_capture_max_inflight_tokens",
                       &ModelConfig::hidden_state_capture_max_inflight_tokens)
        .def_readwrite("hidden_state_capture_max_pending_batches",
                       &ModelConfig::hidden_state_capture_max_pending_batches)
        .def_readwrite("hidden_state_capture_poll_interval_ms", &ModelConfig::hidden_state_capture_poll_interval_ms)
        .def_readwrite("attn_config", &ModelConfig::attn_config)
        .def_readwrite("linear_attention_config", &ModelConfig::linear_attention_config)
        .def_readwrite("hybrid_attention_config", &ModelConfig::hybrid_attention_config)
        .def_readwrite("special_tokens", &ModelConfig::special_tokens)
        .def_readwrite("quant_algo", &ModelConfig::quant_algo)
        .def_readwrite("eplb_config", &ModelConfig::eplb_config)
        .def_readwrite("cache_min_replay_tokens", &ModelConfig::cache_min_replay_tokens)
        .def_readwrite("cache_key_hash_seed", &ModelConfig::cache_key_hash_seed)
        .def_readwrite("kv_cache_spec_descs", &ModelConfig::kv_cache_spec_descs)
        .def_readwrite("use_page_rr_kv_cache", &ModelConfig::use_page_rr_kv_cache)
        // task_type is defined as property below
        .def_readwrite("ckpt_path", &ModelConfig::ckpt_path)
        .def_readwrite("tokenizer_path", &ModelConfig::tokenizer_path)
        .def_readwrite("position_ids_style", &ModelConfig::position_ids_style)
        .def_readwrite("pre_seq_len", &ModelConfig::pre_seq_len)
        .def_readwrite("use_kvcache", &ModelConfig::use_kvcache)
        .def_readwrite("logit_scale", &ModelConfig::logit_scale)
        .def_readwrite("qk_norm", &ModelConfig::qk_norm)
        .def_readwrite("expert_num", &ModelConfig::expert_num)
        .def_readwrite("moe_n_group", &ModelConfig::moe_n_group)
        .def_readwrite("moe_k", &ModelConfig::moe_k)
        .def_readwrite("moe_style", &ModelConfig::moe_style)
        .def_readwrite("moe_layer_index", &ModelConfig::moe_layer_index)
        // Additional C++ fields
        .def_readwrite("deepseek_rope_mscale", &ModelConfig::deepseek_rope_mscale)
        .def_readwrite("deepseek_mscale_all_dim", &ModelConfig::deepseek_mscale_all_dim)
        .def_readwrite("moe_topk_group", &ModelConfig::moe_topk_group)
        .def_readwrite("routed_scaling_factor", &ModelConfig::routed_scaling_factor)
        .def_readwrite("layernorm_eps", &ModelConfig::layernorm_eps)
        .def_readwrite("partial_rotary_factor", &ModelConfig::partial_rotary_factor)
        .def_readwrite("input_embedding_scalar", &ModelConfig::input_embedding_scalar)
        .def_readwrite("residual_scalar", &ModelConfig::residual_scalar)
        .def_readwrite("use_norm_input_residual", &ModelConfig::use_norm_input_residual)
        .def_readwrite("use_norm_attn_out_residual", &ModelConfig::use_norm_attn_out_residual)
        .def_readwrite("input_vocab_size", &ModelConfig::input_vocab_size)
        .def_readwrite("type_vocab_size", &ModelConfig::type_vocab_size)
        .def_readwrite("embedding_size", &ModelConfig::embedding_size)
        .def_readwrite("moe_normalize_expert_scale", &ModelConfig::moe_normalize_expert_scale)
        .def_readwrite("scoring_func", &ModelConfig::scoring_func)
        .def_readwrite("hc_mult", &ModelConfig::hc_mult)
        .def_readwrite("hc_sinkhorn_iters", &ModelConfig::hc_sinkhorn_iters)
        .def_readwrite("hc_eps", &ModelConfig::hc_eps)
        .def_readwrite("swiglu_limit", &ModelConfig::swiglu_limit)
        .def_readwrite("num_hash_layers", &ModelConfig::num_hash_layers)
        .def_readwrite("has_positional_encoding", &ModelConfig::has_positional_encoding)
        .def_readwrite("has_pre_decoder_layernorm", &ModelConfig::has_pre_decoder_layernorm)
        .def_readwrite("has_post_decoder_layernorm", &ModelConfig::has_post_decoder_layernorm)
        .def_readwrite("has_lm_head", &ModelConfig::has_lm_head)
        .def_readwrite("use_attention_linear_bias", &ModelConfig::use_attention_linear_bias)
        .def_readwrite("use_fp32_to_compute_logit", &ModelConfig::use_fp32_to_compute_logit)
        .def_readwrite("add_bias_linear", &ModelConfig::add_bias_linear)
        .def_readwrite("has_moe_norm", &ModelConfig::has_moe_norm)
        .def_readwrite("prefix_projection", &ModelConfig::prefix_projection)
        .def_readwrite("reverse_e_h_norm", &ModelConfig::reverse_e_h_norm)
        // Properties with enum getter and string setter for type conversion
        .def_property(
            "data_type",
            [](const ModelConfig& self) { return self.data_type; },
            [](ModelConfig& self, const std::string& value) { self.set_data_type(value); })
        .def_property(
            "activation_type",
            [](const ModelConfig& self) { return self.activation_type; },
            [](ModelConfig& self, py::object value) {
                if (py::isinstance<ActivationType>(value)) {
                    self.activation_type = value.cast<ActivationType>();
                } else if (py::isinstance<py::str>(value)) {
                    self.set_activation_type(value.cast<std::string>());
                } else {
                    throw std::runtime_error("activation_type must be ActivationType enum or string");
                }
            })
        .def_property(
            "norm_type",
            [](const ModelConfig& self) { return self.norm_type; },
            [](ModelConfig& self, const std::string& value) { self.set_norm_type(value); })
        .def_property(
            "layernorm_type",
            [](const ModelConfig& self) { return self.layernorm_type; },
            [](ModelConfig& self, const std::string& value) { self.set_layer_norm_type(value); })
        .def_property(
            "task_type",
            [](const ModelConfig& self) { return self.task_type; },
            [](ModelConfig& self, py::object value) {
                if (py::isinstance<TaskType>(value)) {
                    self.task_type = value.cast<TaskType>();
                } else if (py::isinstance<py::str>(value)) {
                    self.set_task_type(value.cast<std::string>());
                } else {
                    throw std::runtime_error("task_type must be TaskType enum or string");
                }
            })
        // Fields merged from PyModelConfig
        .def_readwrite("extra_data_path", &ModelConfig::extra_data_path)
        .def_readwrite("local_extra_data_path", &ModelConfig::local_extra_data_path)
        .def_readwrite("model_type", &ModelConfig::model_type)
        .def_readwrite("ptuning_path", &ModelConfig::ptuning_path)
        .def_readwrite("mm_model_config", &ModelConfig::mm_model_config)
        .def("getAttentionConfigs", &ModelConfig::getAttentionConfigs)
        .def("getMtpInputHiddenSize", &ModelConfig::getMtpInputHiddenSize)
        .def("isGatedActivation", &ModelConfig::isGatedActivation)
        .def("isKvCacheQuant", &ModelConfig::isKvCacheQuant)
        .def("to_string", &ModelConfig::to_string);

    // Register VitConfig
    py::class_<VitConfig>(m, "VitConfig")
        .def(py::init<>())
        .def_readwrite("vit_separation", &VitConfig::vit_separation)
        .def("to_string", &VitConfig::to_string)
        .def(py::pickle([](const VitConfig& self) { return py::make_tuple(self.vit_separation); },
                        [](py::tuple t) {
                            if (t.size() != 1)
                                throw std::runtime_error("Invalid state!");
                            VitConfig c;
                            try {
                                c.vit_separation = t[0].cast<VitSeparation>();
                            } catch (const std::exception& e) {
                                throw std::runtime_error(std::string("VitConfig unpickle error: ") + e.what());
                            }
                            return c;
                        }));

    // Register PDSepConfig
    py::class_<PDSepConfig>(m, "PDSepConfig")
        .def(py::init<>())
        .def_readwrite("role_type", &PDSepConfig::role_type)
        .def_readwrite("cache_store_rdma_mode", &PDSepConfig::cache_store_rdma_mode)
        .def_readwrite("cache_store_listen_port", &PDSepConfig::cache_store_listen_port)
        .def_readwrite("cache_store_connect_port", &PDSepConfig::cache_store_connect_port)
        .def_readwrite("cache_store_rdma_listen_port", &PDSepConfig::cache_store_rdma_listen_port)
        .def_readwrite("cache_store_rdma_connect_port", &PDSepConfig::cache_store_rdma_connect_port)
        .def_readwrite("remote_rpc_server_port", &PDSepConfig::remote_rpc_server_port)
        .def_readwrite("prefill_retry_times", &PDSepConfig::prefill_retry_times)
        .def_readwrite("prefill_retry_timeout_ms", &PDSepConfig::prefill_retry_timeout_ms)
        .def_readwrite("load_cache_timeout_ms", &PDSepConfig::load_cache_timeout_ms)
        .def_readwrite("max_rpc_timeout_ms", &PDSepConfig::max_rpc_timeout_ms)
        .def_readwrite("worker_port_offset", &PDSepConfig::worker_port_offset)
        .def_readwrite("decode_linear_tail_only", &PDSepConfig::decode_linear_tail_only)
        .def("to_string", &PDSepConfig::to_string)
        .def(py::pickle(
            [](const PDSepConfig& self) {
                return py::make_tuple(self.role_type,
                                      self.cache_store_rdma_mode,
                                      self.cache_store_listen_port,
                                      self.cache_store_connect_port,
                                      self.cache_store_rdma_listen_port,
                                      self.cache_store_rdma_connect_port,
                                      self.remote_rpc_server_port,
                                      self.prefill_retry_times,
                                      self.prefill_retry_timeout_ms,
                                      self.load_cache_timeout_ms,
                                      self.max_rpc_timeout_ms,
                                      self.worker_port_offset,
                                      self.decode_linear_tail_only);
            },
            [](py::tuple t) {
                if (t.size() == 12 || t.size() == 13 || t.size() == 19 || t.size() == 20) {
                    // The 19-field layout placed four retired fields before these timeouts.
                    const auto  timeout_index = t.size() >= 19 ? 13 : 9;
                    PDSepConfig c;
                    try {
                        c.role_type                           = t[0].cast<RoleType>();
                        c.cache_store_rdma_mode               = t[1].cast<bool>();
                        c.cache_store_listen_port             = t[2].cast<int64_t>();
                        c.cache_store_connect_port            = t[3].cast<int64_t>();
                        c.cache_store_rdma_listen_port        = t[4].cast<int64_t>();
                        c.cache_store_rdma_connect_port       = t[5].cast<int64_t>();
                        c.remote_rpc_server_port              = t[6].cast<int64_t>();
                        c.prefill_retry_times                 = t[7].cast<int64_t>();
                        c.prefill_retry_timeout_ms            = t[8].cast<int64_t>();
                        c.load_cache_timeout_ms               = t[timeout_index].cast<int64_t>();
                        c.max_rpc_timeout_ms                  = t[timeout_index + 1].cast<int64_t>();
                        c.worker_port_offset                  = t[timeout_index + 2].cast<int64_t>();
                        if (t.size() == 13 || t.size() == 20)
                            c.decode_linear_tail_only = t[t.size() == 13 ? 12 : 19].cast<bool>();
                    } catch (const std::exception& e) {
                        throw std::runtime_error(std::string("PDSepConfig unpickle error: ") + e.what());
                    }
                    return c;
                }
                throw std::runtime_error("Invalid PDSepConfig state: expected 12, 13, 19 or 20 fields, got "
                                         + std::to_string(t.size()));
            }));

    // Register PrefillCPConfig
    py::class_<PrefillCPConfig>(m, "PrefillCPConfig")
        .def(py::init<>())
        .def_readwrite("method", &PrefillCPConfig::method)
        .def_readwrite("all_gather_impl", &PrefillCPConfig::all_gather_impl)
        .def_readwrite("comm_buffer_size", &PrefillCPConfig::comm_buffer_size)
        .def_readwrite("kv_cache_sharded", &PrefillCPConfig::kv_cache_sharded)
        .def_readwrite("prefill_cp_size", &PrefillCPConfig::prefill_cp_size)
        .def_readwrite("preserve_tp_layout", &PrefillCPConfig::preserve_tp_layout)
        .def("to_string", &PrefillCPConfig::to_string)
        .def("is_enabled", &PrefillCPConfig::is_enabled)
        .def("is_prefill_enabled", &PrefillCPConfig::is_prefill_enabled)
        .def(py::pickle(
            [](const PrefillCPConfig& self) {
                return py::make_tuple(self.method,
                                      self.comm_buffer_size,
                                      self.kv_cache_sharded,
                                      self.prefill_cp_size,
                                      self.all_gather_impl,
                                      self.preserve_tp_layout);
            },
            [](py::tuple t) {
                if (t.size() != 2 && t.size() != 4 && t.size() != 5 && t.size() != 6)
                    throw std::runtime_error("Invalid state!");
                PrefillCPConfig c;
                try {
                    c.method           = t[0].cast<CPRotateMethod>();
                    c.comm_buffer_size = t[1].cast<size_t>();
                    if (t.size() >= 4) {
                        c.kv_cache_sharded = t[2].cast<bool>();
                        c.prefill_cp_size  = t[3].cast<int64_t>();
                    }
                    if (t.size() == 5 && py::isinstance<py::bool_>(t[4])) {
                        c.preserve_tp_layout = t[4].cast<bool>();
                    } else if (t.size() >= 5) {
                        c.all_gather_impl = t[4].cast<CPAllGatherImpl>();
                    }
                    if (t.size() == 6) {
                        c.preserve_tp_layout = t[5].cast<bool>();
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("PrefillCPConfig unpickle error: ") + e.what());
                }
                return c;
            }));
}
