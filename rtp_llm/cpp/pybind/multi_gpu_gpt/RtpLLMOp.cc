#include <cstddef>
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include <memory>
#include <tuple>
#include <vector>
#include "autil/EnvUtil.h"
#include "autil/Log.h"
#include "c10/util/intrusive_ptr.h"
#include <grpcpp/grpcpp.h>
#include <grpcpp/resource_quota.h>
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/config/MTPModelConfigHelper.h"
#include "rtp_llm/cpp/pybind/ConfigExtract.h"
#include "rtp_llm/cpp/pybind/multi_gpu_gpt/RtpLLMOp.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/WeightsConverter.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "rtp_llm/cpp/pybind/PyUtils.h"
#include "rtp_llm/cpp/models/models_weight/W.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"

using namespace std;
namespace th = torch;

namespace rtp_llm {

namespace {

int64_t getGrpcStopTimeoutMs() {
    constexpr int64_t kDefaultStopTimeoutMs = 600 * 1000;
    const auto        explicit_timeout_ms   = autil::EnvUtil::getEnv("RTP_LLM_STOP_TIMEOUT_MS", int64_t(0));
    if (explicit_timeout_ms > 0) {
        return explicit_timeout_ms;
    }
    const auto shutdown_timeout_s = autil::EnvUtil::getEnv("SHUTDOWN_TIMEOUT", int64_t(600));
    if (shutdown_timeout_s <= 0) {
        return kDefaultStopTimeoutMs;
    }
    return shutdown_timeout_s * 1000;
}

}  // namespace

std::unique_ptr<ProposeModelEngineInitParams>
prepareMTPEngineInitParams(size_t model_id, py::object propose_model, const EngineInitParams& base_params) {
    auto            sp_model = propose_model.attr("model");
    SpeculativeType sp_type  = propose_model.attr("sp_type").cast<SpeculativeType>();
    RTP_LLM_CHECK(sp_type == SP_TYPE_MTP || sp_type == SP_TYPE_EAGLE3 || sp_type == SP_TYPE_EAGLE
                  || sp_type == SP_TYPE_DSPARK);

    std::unique_ptr<std::vector<std::unique_ptr<EngineInitParams>>> mtp_params =
        std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();

    // Get model_config from model (only difference between propose and score models)
    auto model_config = sp_model.attr("model_config").cast<ModelConfig>();

    py::object   py_layers_weights     = sp_model.attr("weight").attr("weights");
    py::object   py_global_weights     = sp_model.attr("weight").attr("global_weights");
    auto         convert               = WeightsConverter(false, model_config.quant_algo);
    auto         py_layers_weights_vec = convertPyObjectToVec(py_layers_weights);
    const size_t weight_count          = py_layers_weights_vec.size();
    size_t       gen_num_per_cycle     = base_params.sp_config.gen_num_per_cycle;

    if (sp_type == SP_TYPE_DSPARK) {
        // DSpARK is one multi-layer draft model: gen_num_per_cycle controls the
        // width of its draft block, not the number of one-layer MTP modules, so
        // it keeps the full checkpoint config instead of an MTP module plan.
        auto gpt_weight = convert.createGptWeights(py_layers_weights, py_global_weights);
        mtp_params->push_back(std::move(std::make_unique<EngineInitParams>(model_id,
                                                                           model_config,
                                                                           base_params.parallelism_config,
                                                                           base_params.runtime_config,
                                                                           base_params.pd_sep_config,
                                                                           base_params.concurrency_config,
                                                                           base_params.fmha_config,
                                                                           base_params.kv_cache_config,
                                                                           base_params.profiling_debug_logging_config,
                                                                           base_params.hw_kernel_config,
                                                                           base_params.device_resource_config,
                                                                           base_params.moe_config,
                                                                           base_params.model_specific_config,
                                                                           base_params.sp_config,
                                                                           base_params.cache_store_config,
                                                                           base_params.misc_config,
                                                                           base_params.arpc_config,
                                                                           base_params.grpc_config,
                                                                           base_params.ffn_disaggregate_config,
                                                                           base_params.vit_config,
                                                                           std::move(*gpt_weight))));
        return std::make_unique<ProposeModelEngineInitParams>(sp_type, gen_num_per_cycle, std::move(mtp_params));
    }

    if (gen_num_per_cycle > 1 && weight_count == 1) {
        RTP_LLM_LOG_WARNING("duplicate py_layers_weights_vec from 1 to sp_config.gen_num_per_cycle: %ld",
                            gen_num_per_cycle);
    }
    if (gen_num_per_cycle != weight_count && !(gen_num_per_cycle > 1 && weight_count == 1)) {
        RTP_LLM_LOG_WARNING(
            "sp_config.gen_num_per_cycle: %ld  != py_layers_weights_vec.size(): %ld", gen_num_per_cycle, weight_count);
    }
    const auto module_plan = buildMTPModuleConfigPlan(model_config, weight_count, gen_num_per_cycle, sp_type);
    const auto model_num   = module_plan.module_configs.size();

    for (size_t i = 0; i < model_num; i++) {
        const auto source_layer = module_plan.source_layer_indices[i];
        RTP_LLM_CHECK_WITH_INFO(source_layer < py_layers_weights_vec.size(),
                                "missing MTP layer weight for module %zu source layer %zu",
                                i,
                                source_layer);
        auto     layer_weigths = py_layers_weights_vec[source_layer];
        py::list tmp;
        tmp.append(layer_weigths);
        auto gpt_weight = convert.createGptWeights(tmp, py_global_weights);
        mtp_params->push_back(std::move(std::make_unique<EngineInitParams>(model_id,
                                                                           module_plan.module_configs[i],
                                                                           base_params.parallelism_config,
                                                                           base_params.runtime_config,
                                                                           base_params.pd_sep_config,
                                                                           base_params.concurrency_config,
                                                                           base_params.fmha_config,
                                                                           base_params.kv_cache_config,
                                                                           base_params.profiling_debug_logging_config,
                                                                           base_params.hw_kernel_config,
                                                                           base_params.device_resource_config,
                                                                           base_params.moe_config,
                                                                           base_params.model_specific_config,
                                                                           base_params.sp_config,
                                                                           base_params.cache_store_config,
                                                                           base_params.misc_config,
                                                                           base_params.arpc_config,
                                                                           base_params.grpc_config,
                                                                           base_params.ffn_disaggregate_config,
                                                                           base_params.vit_config,
                                                                           std::move(*gpt_weight))));
        model_id++;
    }

    return std::make_unique<ProposeModelEngineInitParams>(sp_type, gen_num_per_cycle, std::move(mtp_params));
};

RtpLLMOp::RtpLLMOp() {}

void RtpLLMOp::init(py::object model,
                    py::object engine_config,
                    py::object vit_config,
                    py::object propose_model,
                    py::object token_processor,
                    py::object mm_process_engine,
                    py::object trace_config) {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);

    EngineInitParams params = initModel(model, engine_config, vit_config);

    if (!propose_model.is_none()) {
        if (!propose_model.attr("model").is_none()) {
            params.py_sp_model = propose_model.attr("model").attr("py_model");
        }
    }

    RTP_LLM_LOG_INFO("init engine params success");

    params.showDebugInfo();
    std::unique_ptr<ProposeModelEngineInitParams> propose_params = initProposeModel(propose_model, params);
    telemetry::TelemetryConfig                    telemetry_config;
    // 在释放 GIL 前复制已解析配置；RPC 线程不持有 Python 配置对象。
    if (!trace_config.is_none() && params.parallelism_config.tp_rank == 0) {
        try {
            if (!py::isinstance<py::bool_>(trace_config.attr("enabled"))) {
                throw std::invalid_argument("invalid enabled type");
            }
            telemetry_config.enabled = trace_config.attr("enabled").cast<bool>();
            if (telemetry_config.enabled) {
                telemetry_config.endpoint = trace_config.attr("endpoint").cast<std::string>();
                for (auto item : trace_config.attr("headers").attr("items")()) {
                    auto pair = py::cast<py::tuple>(item);
                    telemetry_config.headers.emplace(pair[0].cast<std::string>(), pair[1].cast<std::string>());
                }
                telemetry_config.certificate           = trace_config.attr("certificate").cast<std::string>();
                telemetry_config.service_name          = trace_config.attr("service_name").cast<std::string>();
                telemetry_config.scope_version         = trace_config.attr("scope_version").cast<std::string>();
                telemetry_config.source                = trace_config.attr("source").cast<std::string>();
                telemetry_config.sampler_ratio         = trace_config.attr("sampler_ratio").cast<double>();
                telemetry_config.max_queue_size        = trace_config.attr("max_queue_size").cast<size_t>();
                telemetry_config.max_export_batch_size = trace_config.attr("max_export_batch_size").cast<size_t>();
                telemetry_config.schedule_delay_ms     = trace_config.attr("schedule_delay_ms").cast<int64_t>();
                telemetry_config.http_timeout_ms       = trace_config.attr("http_timeout_ms").cast<int64_t>();
            }
        } catch (...) {
            telemetry_config = telemetry::TelemetryConfig{};
            RTP_LLM_LOG_WARNING("telemetry disabled: role=backend field=config reason=conversion_failed");
        }
    }

    // engine_creator routes embedding tasks through RtpEmbeddingOp, not this generation op.
    if (py::hasattr(model, "custom_module") && !model.attr("custom_module").is_none()) {
        TORCH_CHECK(!params.py_model.is_none(), "custom output requires a Python model");
        RTP_LLM_CHECK_WITH_INFO(params.pd_sep_config.role_type == RoleType::PDFUSION && !propose_params
                                    && params.sp_config.type == SP_TYPE_NONE,
                                "custom output requires PDFUSION without speculative decoding");
        // Hidden states are replicated; only rank 0 owns response streams.
        if (params.parallelism_config.tp_rank == 0) {
            params.py_model.attr("custom_output_handler") = model.attr("custom_module").attr("handler");
        }
    }

    // Keep startup on the pybind caller so initialization errors reach Python.
    // The caller holds the GIL while the Python-owned arguments are destroyed.
    initRPCServer(std::move(params),
                  std::move(propose_params),
                  std::move(token_processor),
                  std::move(mm_process_engine),
                  std::move(telemetry_config));
}

EngineInitParams RtpLLMOp::initModel(py::object model, py::object engine_config, py::object vit_config) {
    try {
        // Get model_config from model
        auto model_config = model.attr("model_config").cast<ModelConfig>();

        // Extract individual config members from engine_config
        auto parallelism_config = engine_config.attr("parallelism_config").cast<ParallelismConfig>();
        auto runtime_config     = engine_config.attr("runtime_config").cast<RuntimeConfig>();
        auto pd_sep_config      = engine_config.attr("pd_sep_config").cast<PDSepConfig>();
        auto concurrency_config = engine_config.attr("concurrency_config").cast<ConcurrencyConfig>();
        auto fmha_config        = engine_config.attr("fmha_config").cast<FMHAConfig>();
        auto kv_cache_config    = engine_config.attr("kv_cache_config").cast<KVCacheConfig>();
        auto profiling_debug_logging_config =
            engine_config.attr("profiling_debug_logging_config").cast<ProfilingDebugLoggingConfig>();
        auto hw_kernel_config       = engine_config.attr("hw_kernel_config").cast<HWKernelConfig>();
        auto device_resource_config = engine_config.attr("device_resource_config").cast<DeviceResourceConfig>();
        auto moe_config             = engine_config.attr("moe_config").cast<MoeConfig>();
        auto model_specific_config  = engine_config.attr("model_specific_config").cast<ModelSpecificConfig>();
        auto sp_config              = engine_config.attr("sp_config").cast<SpeculativeExecutionConfig>();
        auto cache_store_config     = engine_config.attr("cache_store_config").cast<CacheStoreConfig>();
        auto misc_config            = engine_config.attr("misc_config").cast<MiscellaneousConfig>();
        auto arpc_config            = engine_config.attr("arpc_config").cast<ArpcConfig>();
        auto grpc_config            = engine_config.attr("grpc_config").cast<GrpcConfig>();
        auto grammar_config         = engine_config.attr("grammar_config").cast<GrammarConfig>();

        if (sp_config.sp_dspark_ngram_mode != "off" || sp_config.sp_dspark_verify_max_draft_tokens != 0) {
            sp_config.verifyDraftWidth();
            if (sp_config.sp_dspark_ngram_mode == "tail_extend") {
#if USING_CUDA
                RTP_LLM_CHECK_WITH_INFO(
                    sp_config.model_type == "deepseek_v41_dspark" && kv_cache_config.fp8_kv_cache
                        && (pd_sep_config.role_type == RoleType::PREFILL
                            || (pd_sep_config.role_type == RoleType::DECODE && parallelism_config.tp_size == 1)),
                    "DSpARK ngram tail requires V4.1 FP8 KV cache and separate prefill / TP=1 decode");
#else
                RTP_LLM_CHECK_WITH_INFO(false, "DSpARK ngram tail requires CUDA");
#endif
            }
        }
        if (sp_config.type == SP_TYPE_DSPARK) {
            sp_config.sp_dspark_draft_rows_by_batch = py::module_::import("rtp_llm.config.engine_config")
                                                          .attr("dspark_draft_rows_by_batch")(engine_config)
                                                          .cast<std::vector<int64_t>>();
        }

        // Extract vit_config
        const VitConfig vit_config_cpp = extractVitConfig(vit_config);

        py::object py_layers_weights = model.attr("weight").attr("weights");
        py::object py_global_weights = model.attr("weight").attr("global_weights");

        auto convert    = WeightsConverter(false, model_config.quant_algo);
        auto gpt_weight = convert.createGptWeights(py_layers_weights, py_global_weights);

        auto py_model       = model.attr("py_model");
        auto weight_manager = model.attr("weight_manager");
        // TODO(wangyin.yx): Only one of `py_model` and `gpt_weight` is actually needed.

        EngineInitParams params(model_id_,
                                model_config,
                                parallelism_config,
                                runtime_config,
                                pd_sep_config,
                                concurrency_config,
                                fmha_config,
                                kv_cache_config,
                                profiling_debug_logging_config,
                                hw_kernel_config,
                                device_resource_config,
                                moe_config,
                                model_specific_config,
                                sp_config,
                                cache_store_config,
                                misc_config,
                                arpc_config,
                                grpc_config,
                                parallelism_config.ffn_disaggregate_config,
                                vit_config_cpp,
                                std::move(*gpt_weight),
                                py_model,
                                weight_manager);
        params.grammar_config   = grammar_config;
        params.nccl_comm_config = engine_config.attr("nccl_comm_config").cast<NcclCommConfig>();
        params.server_config    = engine_config.attr("server_config");
        params.grammar_config   = engine_config.attr("grammar_config").cast<GrammarConfig>();
        model_id_++;
        if (parallelism_config.tp_rank == 0) {
            // kmon metric init
            (void)initKmonitorFactory();
            auto kmon_tags = kmonitor::MetricsTags();
            kmon_tags.AddTag("dp_rank", std::to_string(parallelism_config.dp_rank));
            params.metrics_reporter.reset(new kmonitor::MetricsReporter("", "", kmon_tags));
        }
        return params;
    } catch (const std::exception& e) {
        RTP_LLM_FAIL("init engine params failed, error msg: %s", e.what());
        return EngineInitParams();
    }
}

std::unique_ptr<ProposeModelEngineInitParams> RtpLLMOp::initProposeModel(py::object              propose_model,
                                                                         const EngineInitParams& base_params) {
    try {
        if (propose_model.is_none()) {
            return nullptr;
        }
        std::unique_ptr<ProposeModelEngineInitParams> params  = nullptr;
        SpeculativeType                               sp_type = propose_model.attr("sp_type").cast<SpeculativeType>();
        if (sp_type == SP_TYPE_VANILLA) {
            py::object sp_model = propose_model.attr("model");
            // Get model_config from model (only difference between propose and score models)
            auto model_config = sp_model.attr("model_config").cast<ModelConfig>();

            py::object py_layers_weights = sp_model.attr("weight").attr("weights");
            py::object py_global_weights = sp_model.attr("weight").attr("global_weights");

            auto convert    = WeightsConverter(false, model_config.quant_algo);
            auto gpt_weight = convert.createGptWeights(py_layers_weights, py_global_weights);

            size_t gen_num_per_cycle = base_params.sp_config.gen_num_per_cycle;
            params                   = std::make_unique<ProposeModelEngineInitParams>(
                model_id_, sp_type, gen_num_per_cycle, model_config, base_params, std::move(*gpt_weight));
            model_id_++;
        } else if (sp_type == SP_TYPE_MTP || sp_type == SP_TYPE_EAGLE || sp_type == SP_TYPE_EAGLE3
                   || sp_type == SP_TYPE_DSPARK) {
            params = prepareMTPEngineInitParams(model_id_, propose_model, base_params);
            if (sp_type == SP_TYPE_MTP) {
                size_t gen_num_per_cycle = base_params.sp_config.gen_num_per_cycle;
                model_id_ += gen_num_per_cycle;
            } else {
                model_id_++;
            }
        } else if (sp_type == SP_TYPE_DETERMINISTIC) {
            // Get gen_num_per_cycle directly from propose_model.gen_num_per_circle
            size_t gen_num_per_cycle = propose_model.attr("gen_num_per_circle").cast<size_t>();
            params                   = std::make_unique<ProposeModelEngineInitParams>(sp_type, gen_num_per_cycle);
        } else {
            RTP_LLM_FAIL("sp_type %s not support", SpeculativeExecutionConfig::to_string(sp_type).c_str());
        }
        return params;
    } catch (const std::exception& e) {
        RTP_LLM_FAIL("init propose engine params failed, error msg: %s", e.what());
        return nullptr;
    }
}

void RtpLLMOp::initRPCServer(const EngineInitParams                        maga_init_params,
                             std::unique_ptr<ProposeModelEngineInitParams> propose_params,
                             py::object                                    token_processor,
                             py::object                                    mm_process_engine,
                             telemetry::TelemetryConfig                    trace_config) {
    std::string server_address;
    {
        pybind11::gil_scoped_acquire acquire;
        int64_t                      http_port = maga_init_params.server_config.attr("http_port").cast<int64_t>();
        int64_t model_rpc_port                 = maga_init_params.server_config.attr("rpc_server_port").cast<int64_t>();
        auto    role_type                      = maga_init_params.pd_sep_config.role_type;
        // NOTE: ip/ip段可自定义为所需范围。
        server_address = "0.0.0.0:" + std::to_string(model_rpc_port);
        // trace telemetry runtime: init once role/rank are known; only
        // tp_rank==0 enables span production, and it is off unless explicitly
        // enabled by env
        {
            std::string trace_role;
            switch (role_type) {
                case RoleType::PDFUSION:
                    trace_role = "pdfusion";
                    break;
                case RoleType::PREFILL:
                    trace_role = "prefill";
                    break;
                case RoleType::DECODE:
                    trace_role = "decode";
                    break;
                case RoleType::VIT:
                    trace_role = "vit";
                    break;
                case RoleType::FRONTEND:
                    trace_role = "frontend";
                    break;
                default:
                    trace_role = "unknown";
                    break;
            }
            telemetry::TelemetryRuntime::init(trace_config,
                                              trace_role,
                                              maga_init_params.parallelism_config.tp_rank,
                                              maga_init_params.parallelism_config.dp_rank,
                                              maga_init_params.parallelism_config.world_rank);
        }
        std::unique_ptr<RpcServiceImpl> rpc_service;
        if (role_type == RoleType::PREFILL || role_type == RoleType::DECODE) {
            rpc_service = std::make_unique<RemoteRpcServiceImpl>();
        } else {
            rpc_service = std::make_unique<LocalRpcServiceImpl>();
        }
        grpc::Status grpc_status = rpc_service->init(maga_init_params, std::move(propose_params), mm_process_engine);
        if (!grpc_status.ok()) {
            RTP_LLM_FAIL("init rpc server failed, error msg: %s", grpc_status.error_message().c_str());
        }
        // stop() requires an initialized engine. Failed service construction
        // is destroyed locally under the GIL instead of publishing partial state.
        model_rpc_service_ = std::move(rpc_service);

        // NOTE: ip/ip段可自定义为所需范围。
        std::string http_server_address("tcp:0.0.0.0:" + std::to_string(http_port));
        http_server_.reset(new HttpApiServer(model_rpc_service_->getEngine(),
                                             model_rpc_service_->getMultimodalProcessor(),
                                             http_server_address,
                                             maga_init_params,
                                             token_processor));
        std::weak_ptr<HttpApiServer> http_server = http_server_;
        model_rpc_service_->setExternalDrainCallbacks(
            [http_server] {
                if (auto server = http_server.lock()) {
                    server->beginShutdown();
                }
            },
            [http_server] {
                auto server = http_server.lock();
                return server ? server->onflightRequestNum() : size_t(0);
            });
        if (model_rpc_port < 0) {
            return;
        }
    }
    pybind11::gil_scoped_release release;
    grpc::ServerBuilder          builder;
    // Set large message limits as C++-level defaults (overridable via server_config from grpc_group_args.py)
    builder.AddChannelArgument(GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH, 1024 * 1024 * 1024);
    builder.AddChannelArgument(GRPC_ARG_MAX_SEND_MESSAGE_LENGTH, 1024 * 1024 * 1024);
    const GrpcConfig& grpc_config   = maga_init_params.grpc_config;
    auto              server_config = grpc_config.get_server_config();
    for (auto it = server_config.begin(); it != server_config.end(); ++it) {
        RTP_LLM_LOG_INFO("grpc server add channel argument %s: %d", it->first.c_str(), it->second);
        builder.AddChannelArgument(it->first, it->second);
    }
    if (grpc_config.max_server_pollers > 0) {
        builder.SetSyncServerOption(grpc::ServerBuilder::MAX_POLLERS, grpc_config.max_server_pollers);
        RTP_LLM_LOG_INFO("grpc sync server MAX_POLLERS: %d", grpc_config.max_server_pollers);
    }
    builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());
    builder.RegisterService(model_rpc_service_.get());

    grpc_server_ = builder.BuildAndStart();
    RTP_LLM_CHECK_WITH_INFO(grpc_server_ != nullptr, "grpc server start failed at address " + server_address);

    RTP_LLM_LOG_INFO("Server listening on %s", server_address.c_str());
    // BuildAndStart owns the gRPC polling threads; the member keeps the server
    // alive until stop() calls Shutdown(). No separate Wait() thread is needed.
}

void RtpLLMOp::startHttpServer(py::object model_weights_loader,
                               py::object world_info,
                               py::object tokenizer,
                               py::object render) {
    if (http_server_ == nullptr) {
        RTP_LLM_FAIL("normal HTTP Server nullptr error.");
        return;
    }
    if (http_server_->start(model_weights_loader, world_info, tokenizer, render)) {
        RTP_LLM_LOG_INFO("normal HTTP Server listening on %s", http_server_->getListenAddr().c_str());
    } else {
        RTP_LLM_FAIL("normal HTTP Server start fail.");
    }
}

void RtpLLMOp::stop() {
    markKmonServiceDraining();
    // Python forwards (including CUDA graph replay) still need the GIL while
    // requests drain. Release it before waiting, including on another stop().
    pybind11::gil_scoped_release release;
    std::lock_guard<std::mutex>  stop_lock(stop_mutex_);
    if (is_server_shutdown_) {
        return;
    }
    auto deadline = std::chrono::system_clock::now() + std::chrono::milliseconds(getGrpcStopTimeoutMs());
    if (model_rpc_service_) {
        model_rpc_service_->beginShutdown();
        if (!model_rpc_service_->waitForDrain(deadline)) {
            RTP_LLM_LOG_WARNING("RPC drain deadline expired; cancelling remaining requests");
            deadline = std::chrono::system_clock::now();
        }
    }
    if (grpc_server_) {
        // Use the remaining drain budget; a synchronous Shutdown() without a
        // deadline can wait forever for a stalled streaming client.
        grpc_server_->Shutdown(deadline);
        grpc_server_.reset();
    }
    if (model_rpc_service_) {
        model_rpc_service_->stop();
    }
    if (http_server_) {
        http_server_->stop();
    }
    {
        // These objects own Python model/tokenizer references.
        pybind11::gil_scoped_acquire acquire;
        http_server_.reset();
        model_rpc_service_.reset();
    }
    is_server_shutdown_ = true;
    // Release grammar workers and their reporter while KMonitor is alive.
    LogitsProcessorFactory::shutdown();
    telemetry::TelemetryRuntime::shutdown();
    stopKmonitorFactory();
}

RtpLLMOp::~RtpLLMOp() {
    stop();
}

void RtpLLMOp::pause() {
    auto engine = model_rpc_service_->getEngine();
    engine->pause();
}

void RtpLLMOp::restart() {
    auto engine = model_rpc_service_->getEngine();
    engine->restart();
}

void registerRtpLLMOp(const py::module& m) {
    pybind11::class_<RtpLLMOp>(m, "RtpLLMOp")
        .def_static("mark_metrics_draining", &markKmonServiceDraining)
        .def(pybind11::init<>())
        .def("init",
             &RtpLLMOp::init,
             py::arg("model"),
             py::arg("engine_config"),
             py::arg("vit_config"),
             py::arg("propose_model"),
             py::arg("token_processor"),
             py::arg("mm_process_engine"),
             py::arg("trace_config") = py::none())
        .def("start_http_server",
             &RtpLLMOp::startHttpServer,
             py::arg("model_weights_loader"),
             py::arg("world_info"),
             py::arg("tokenizer"),
             py::arg("render"))
        .def("stop", &RtpLLMOp::stop);
}

}  // namespace rtp_llm
