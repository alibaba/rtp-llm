#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#define private public
#define protected public
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheSpecDesc.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/MTPModelConfigHelper.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/WeightsConverter.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateConfig.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/models_weight/W.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPTransport.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#undef protected
#undef private

namespace py = pybind11;

namespace rtp_llm::e2e_test {

namespace {

void ensureRuntimeReady(size_t device_id = 0) {
    if (!rtp_llm::isRuntimeInitialized()) {
        rtp_llm::initRuntime(device_id);
    }
}

void setDefaultMhaDescs(ModelConfig& cfg) {
    cfg.kv_cache_spec_descs.assign(
        static_cast<size_t>(std::max<int64_t>(1, cfg.num_layers)),
        {KVCacheSpecDesc{"full", KVCacheSpecType::MultiHeadAttention}});
}

std::unique_ptr<Weights> buildSyntheticWeights(int64_t               vocab_size,
                                               int64_t               hidden_size,
                                               int64_t               num_layers,
                                               const torch::Tensor&  lm_head_weight,
                                               const torch::Tensor&  d2t_map = torch::Tensor()) {
    auto globals = std::make_unique<TensorMap>();
    auto bf16_cuda = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);

    torch::Tensor emb = torch::zeros({vocab_size, hidden_size}, bf16_cuda);
    torch::Tensor lm_h = lm_head_weight.defined()
                             ? lm_head_weight.to(torch::kCUDA, torch::kBFloat16).contiguous()
                             : torch::zeros({vocab_size, hidden_size}, bf16_cuda);
    globals->emplace(W::embedding, emb);
    globals->emplace(W::lm_head, lm_h);

    auto layers = std::make_unique<TensorMaps>(static_cast<size_t>(std::max<int64_t>(1, num_layers)));
    auto weights = WeightsConverter(false).createGptWeights(std::move(layers), std::move(globals));
    if (d2t_map.defined() && d2t_map.numel() > 0) {
        weights->d2t_map = d2t_map.to(torch::kCUDA, torch::kInt64).contiguous();
    }
    return weights;
}

class InMemoryP2PWork final: public P2PWork {
public:
    explicit InMemoryP2PWork(torch::Tensor tensor, std::function<void(const torch::Tensor&)> on_wait = {}):
        tensor_(std::move(tensor)), on_wait_(std::move(on_wait)) {
        if (tensor_.is_cuda()) {
            ready_.emplace(cuda_graph::makeGraphEvent());
            ready_->record(cuda_graph::graphGetCurrentStream());
        }
    }

    void wait() override {
        if (on_wait_) {
            on_wait_(tensor_);
        }
        if (ready_) {
            ready_->block(cuda_graph::graphGetCurrentStream());
        }
        waited_ = true;
    }

    bool isCompleted() override {
        return ready_ ? ready_->query() : waited_;
    }

private:
    torch::Tensor                             tensor_;
    std::function<void(const torch::Tensor&)> on_wait_;
    std::optional<torch::Event>               ready_;
    bool                                      waited_ = false;
};

struct PipeQueue {
    std::mutex                        mutex;
    std::condition_variable           cv;
    std::deque<torch::Tensor>         items;
    bool                              closed = false;

    void push(torch::Tensor t) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            items.push_back(t.clone());
        }
        cv.notify_one();
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            closed = true;
        }
        cv.notify_all();
    }

    torch::Tensor pop() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this] { return !items.empty() || closed; });
        if (items.empty()) {
            throw std::runtime_error("PipeQueue closed before item arrived");
        }
        auto t = std::move(items.front());
        items.pop_front();
        return t;
    }
};

struct BidirectionalPipe {
    std::unordered_map<std::string, std::shared_ptr<PipeQueue>> stage0_to_stage1;
    std::shared_ptr<PipeQueue>                                  stage1_to_stage0_result;

    BidirectionalPipe() {
        stage0_to_stage1[kPPCpuGroupName]    = std::make_shared<PipeQueue>();
        stage0_to_stage1[kPPDeviceGroupName] = std::make_shared<PipeQueue>();
        stage1_to_stage0_result              = std::make_shared<PipeQueue>();
    }

    void closeAll() {
        for (auto& kv : stage0_to_stage1) {
            kv.second->close();
        }
        stage1_to_stage0_result->close();
    }
};

class StageEndpointPPTransport final: public PPTransport {
public:
    StageEndpointPPTransport(std::shared_ptr<BidirectionalPipe> pipe, bool is_first_stage):
        pipe_(std::move(pipe)), is_first_stage_(is_first_stage) {}

    std::unique_ptr<PPCommTicket> asyncSend(const torch::Tensor& tensor, const std::string& group_name) override {
        if (is_first_stage_) {
            pipe_->stage0_to_stage1.at(group_name)->push(tensor);
        } else {
            // Stage 1 sends execution results back to Stage 0 on kPPResultGroupName.
            pipe_->stage1_to_stage0_result->push(tensor);
        }
        return std::make_unique<PPCommTicket>(std::make_unique<InMemoryP2PWork>(tensor));
    }

    std::unique_ptr<PPCommTicket> asyncReceive(torch::Tensor& tensor, const std::string& group_name) override {
        if (is_first_stage_) {
            // Stage 0 receives execution results from Stage 1 asynchronously on wait().
            auto q = pipe_->stage1_to_stage0_result;
            return std::make_unique<PPCommTicket>(
                std::make_unique<InMemoryP2PWork>(tensor, [q](torch::Tensor target) {
                    auto src = q->pop();
                    target.copy_(src);
                }));
        }
        auto src = pipe_->stage0_to_stage1.at(group_name)->pop();
        tensor.copy_(src, /*non_blocking=*/src.is_pinned());
        return std::make_unique<PPCommTicket>(std::make_unique<InMemoryP2PWork>(tensor));
    }

private:
    std::shared_ptr<BidirectionalPipe> pipe_;
    bool                               is_first_stage_;
};

// Stage-0 pass-through C++ model when running 2-stage PPExecutor locally on 1 GPU.
// Stage 0 builds the execution plan, sends dummy intermediate activations to Stage 1,
// and Stage 1 runs the full Python target + Python draft models.
class PassThroughStage0Model final: public ModelBase {
public:
    explicit PassThroughStage0Model(int64_t hidden_size): hidden_size_(hidden_size) {}

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        GptModelOutputs out;
        const int64_t   tokens = inputs.combo_tokens.defined() ? inputs.combo_tokens.numel() : 0;
        auto            opts   = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
        out.pp_intermediates["hidden_states"] = torch::zeros({tokens, hidden_size_}, opts);
        return out;
    }

    PPIntermediateTensors makePPWarmUpInputTensors(const GptModelInputs& inputs, bool) override {
        const int64_t tokens = inputs.combo_tokens.defined() ? inputs.combo_tokens.numel() : 0;
        auto          opts   = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
        return {{{"hidden_states", torch::zeros({tokens, hidden_size_}, opts)}}};
    }

private:
    int64_t hidden_size_;
};

std::shared_ptr<GenerateInput> makeGenerateInput(int64_t                                 request_id,
                                                 const std::vector<int32_t>&             input_ids,
                                                 int32_t                                 max_new_tokens,
                                                 bool                                    do_sample,
                                                 float                                   temperature,
                                                 int32_t                                 top_k,
                                                 float                                   top_p,
                                                 const std::vector<std::vector<int32_t>>& stop_words_list,
                                                 const std::optional<std::vector<int32_t>>& mm_locs,
                                                 const std::optional<std::vector<int32_t>>& text_tokens_mask,
                                                 const std::optional<std::vector<torch::Tensor>>& mm_features,
                                                 const std::optional<std::vector<torch::Tensor>>& mm_extra_input,
                                                 bool                                    force_sp_accept,
                                                 bool                                    reuse_cache) {
    auto query                                   = std::make_shared<GenerateInput>();
    query->request_id                            = request_id;
    query->input_ids                             = torch::tensor(input_ids, torch::kInt32);
    query->generate_config                       = std::make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens       = max_new_tokens;
    query->generate_config->do_sample            = do_sample;
    query->generate_config->temperature          = temperature;
    query->generate_config->top_k                = top_k;
    query->generate_config->top_p                = top_p;
    query->generate_config->stop_words_list      = stop_words_list;
    query->generate_config->force_sp_accept      = force_sp_accept;
    query->generate_config->reuse_cache          = reuse_cache;
    if (mm_locs.has_value()) {
        query->mm_locs = torch::tensor(*mm_locs, torch::kInt32);
    }
    if (text_tokens_mask.has_value()) {
        query->text_tokens_mask = torch::tensor(*text_tokens_mask, torch::kInt32);
    }
    if (mm_features.has_value()) {
        query->multimodal_features = *mm_features;
    }
    if (mm_extra_input.has_value()) {
        query->mm_extra_input = *mm_extra_input;
    }
    return query;
}

}  // namespace

class SpeculativeHarnessSession {
public:
    SpeculativeHarnessSession(py::object           target_py_model,
                              py::object           draft_py_model,
                              SpeculativeType      sp_type,
                              std::string          executor_kind,
                              int64_t              gen_num_per_cycle,
                              int64_t              vocab_size,
                              int64_t              hidden_size,
                              int64_t              target_num_layers,
                              int64_t              draft_num_layers,
                              int64_t              num_heads,
                              int64_t              kv_head_num,
                              int64_t              size_per_head,
                              int64_t              tokens_per_block,
                              int64_t              max_seq_len,
                              int64_t              dspark_mask_token_id,
                              bool                 dspark_sample_from_anchor,
                              bool                 allow_cuda_graph,
                              bool                 is_multimodal,
                              int64_t              position_id_len_factor,
                              int64_t              mm_position_ids_style,
                              RoleType             role_type,
                              int64_t              eos_token_id,
                              int64_t              hc_mult,
                              int64_t              draft_vocab_size,
                              torch::Tensor        target_lm_head_weight,
                              torch::Tensor        draft_lm_head_weight,
                              int64_t              prefill_chunk_size,
                              bool                 reuse_cache,
                              std::string          target_model_type,
                              std::string          draft_model_type,
                              int64_t              indexer_topk,
                              bool                 is_sparse,
                              bool                 has_positional_encoding,
                              torch::Tensor        d2t_map):
        executor_kind_(std::move(executor_kind)),
        sp_type_(sp_type),
        gen_num_per_cycle_(gen_num_per_cycle),
        prefill_chunk_size_(prefill_chunk_size),
        reuse_cache_(reuse_cache) {
        ensureRuntimeReady(0);

        const int64_t eff_draft_vocab = draft_vocab_size > 0 ? draft_vocab_size : vocab_size;
        const bool    is_pp           = (executor_kind_ == "pp");

        // Configure target ModelConfig
        model_config_.model_type                          = std::move(target_model_type);
        model_config_.vocab_size                          = vocab_size;
        model_config_.input_vocab_size                    = vocab_size;
        model_config_.hidden_size                         = hidden_size;
        model_config_.num_layers                          = is_pp ? std::max<int64_t>(2, target_num_layers + 1) : target_num_layers;
        model_config_.max_seq_len                         = max_seq_len;
        model_config_.data_type                           = DataType::TYPE_BF16;
        model_config_.activation_type                     = ActivationType::Silu;
        model_config_.norm_type                           = NormType::rmsnorm;
        model_config_.hc_mult                             = hc_mult;
        model_config_.special_tokens.eos_token_id         = eos_token_id;
        model_config_.attn_config.head_num                = num_heads;
        model_config_.attn_config.kv_head_num             = kv_head_num;
        model_config_.attn_config.size_per_head           = size_per_head;
        model_config_.attn_config.tokens_per_block        = tokens_per_block;
        model_config_.attn_config.kernel_tokens_per_block = tokens_per_block;
        model_config_.attn_config.kv_cache_dtype          = KvCacheDataType::BASE;
        model_config_.attn_config.rope_config.index_factor = static_cast<int>(position_id_len_factor);
        model_config_.attn_config.is_sparse               = is_sparse;
        model_config_.attn_config.indexer_topk            = indexer_topk;
        model_config_.mm_model_config.is_multimodal       = is_multimodal;
        model_config_.mm_model_config.mm_position_ids_style = static_cast<int>(mm_position_ids_style);
        model_config_.has_positional_encoding             = has_positional_encoding;
        setDefaultMhaDescs(model_config_);

        // Configure draft ModelConfig
        ModelConfig draft_config                  = model_config_;
        draft_config.model_type                   = std::move(draft_model_type);
        draft_config.num_layers                   = draft_num_layers;
        draft_config.vocab_size                   = eff_draft_vocab;
        draft_config.input_vocab_size             = eff_draft_vocab;
        setDefaultMhaDescs(draft_config);

        // Configure RuntimeConfig, SpeculativeExecutionConfig, KVCacheConfig
        runtime_config_.max_generate_batch_size                      = 16;
        runtime_config_.fifo_scheduler_config.max_context_batch_size = 16;
        runtime_config_.fifo_scheduler_config.max_batch_tokens_size  = std::max<int64_t>(4096, max_seq_len * 4);
        runtime_config_.fifo_scheduler_config.prefill_chunk_size     = prefill_chunk_size;
        runtime_config_.reserve_runtime_mem_mb                       = 256;
        runtime_config_.warm_up                                      = false;

        kv_cache_config_.test_block_num            = 128;
        kv_cache_config_.seq_size_per_block        = tokens_per_block;
        kv_cache_config_.kernel_seq_size_per_block = tokens_per_block;
        kv_cache_config_.reuse_cache               = reuse_cache;
        kv_cache_config_.enable_device_cache       = true;

        SpeculativeExecutionConfig sp_config;
        sp_config.type                          = sp_type;
        sp_config.gen_num_per_cycle             = gen_num_per_cycle;
        sp_config.sp_dspark_mask_token_id       = dspark_mask_token_id;
        sp_config.sp_dspark_sample_from_anchor  = dspark_sample_from_anchor;

        ParallelismConfig par_cfg;
        par_cfg.tp_size    = 1;
        par_cfg.dp_size    = 1;
        par_cfg.pp_size    = is_pp ? 2 : 1;
        par_cfg.world_size = is_pp ? 2 : 1;
        par_cfg.pp_rank    = is_pp ? 1 : 0;
        par_cfg.world_rank = is_pp ? 1 : 0;
        par_cfg.role_type  = role_type;
        if (is_pp) {
            par_cfg.pp_stage_layer_counts = {1, model_config_.num_layers - 1};
        }

        PDSepConfig pd_cfg;
        pd_cfg.role_type = role_type;

        HWKernelConfig hw_cfg;
        hw_cfg.enable_cuda_graph = allow_cuda_graph;

        auto cache_sp_config = sp_config;
        if (!isBlockDraftType(sp_type)) {
            cache_sp_config.gen_num_per_cycle = 1;
        }
        const bool is_eagle = (sp_type == SP_TYPE_EAGLE || sp_type == SP_TYPE_EAGLE3);
        const bool is_mtp   = !is_eagle;
        auto cache_cfg = CacheConfigCreator::createConfig(
            model_config_, par_cfg, kv_cache_config_, cache_sp_config, &draft_config, is_mtp, is_eagle);
        const uint32_t block_num = CacheConfigCreator::computeLocalBlockNum(
            cache_cfg, model_config_, runtime_config_, kv_cache_config_, par_cfg, std::nullopt, cache_sp_config);
        cache_cfg.finalizeBlockNums(block_num, runtime_config_);

        cache_manager_ = std::make_shared<KVCacheManager>(cache_cfg,
                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          kv_cache_config_,
                                                          par_cfg,
                                                          runtime_config_);
        RTP_LLM_CHECK_WITH_INFO(cache_manager_->init(), "E2E harness KVCacheManager::init failed");
        resource_context_.cache_manager = cache_manager_;
        resource_context_.reuse_cache   = reuse_cache;
        resource_context_.role_type     = role_type;

        auto target_weights =
            buildSyntheticWeights(vocab_size, hidden_size, model_config_.num_layers, target_lm_head_weight);

        EngineInitParams target_params(0,
                                       model_config_,
                                       par_cfg,
                                       runtime_config_,
                                       pd_cfg,
                                       ConcurrencyConfig{},
                                       FMHAConfig{},
                                       kv_cache_config_,
                                       ProfilingDebugLoggingConfig{},
                                       hw_cfg,
                                       MoeConfig{},
                                       sp_config,
                                       CacheStoreConfig{},
                                       MiscellaneousConfig{},
                                       ArpcConfig{},
                                       GrpcConfig{},
                                       VitConfig{},
                                       std::move(*target_weights),
                                       target_py_model,
                                       py::none());
        target_params.py_sp_model = draft_py_model;

        auto mtp_model_params = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        if (isBlockDraftType(sp_type)) {
            auto draft_weights =
                buildSyntheticWeights(eff_draft_vocab, hidden_size, draft_num_layers, draft_lm_head_weight, d2t_map);
            if (sp_type == SP_TYPE_DSPARK) {
                // Keep C++ DSpARK (owns_draft_sampling=False) functional on origin/main's Markov path.
                auto bf16_cuda = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
                draft_weights->dspark_markov_w1 = torch::zeros({vocab_size, 16}, bf16_cuda);
                draft_weights->dspark_markov_w2 = torch::zeros({eff_draft_vocab, 16}, bf16_cuda);
            }
            auto draft_params = std::make_unique<EngineInitParams>(1,
                                                                   draft_config,
                                                                   par_cfg,
                                                                   runtime_config_,
                                                                   pd_cfg,
                                                                   ConcurrencyConfig{},
                                                                   FMHAConfig{},
                                                                   kv_cache_config_,
                                                                   ProfilingDebugLoggingConfig{},
                                                                   hw_cfg,
                                                                   MoeConfig{},
                                                                   sp_config,
                                                                   CacheStoreConfig{},
                                                                   MiscellaneousConfig{},
                                                                   ArpcConfig{},
                                                                   GrpcConfig{},
                                                                   VitConfig{},
                                                                   std::move(*draft_weights),
                                                                   py::none(),
                                                                   py::none());
            mtp_model_params->push_back(std::move(draft_params));
        } else {
            auto plan = buildMTPModuleConfigPlan(draft_config,
                                                 static_cast<size_t>(std::max<int64_t>(1, draft_num_layers)),
                                                 static_cast<size_t>(std::max<int64_t>(1, gen_num_per_cycle)),
                                                 sp_type);
            for (size_t i = 0; i < plan.module_configs.size(); ++i) {
                auto draft_weights =
                    buildSyntheticWeights(eff_draft_vocab, hidden_size, 1, draft_lm_head_weight, d2t_map);
                auto draft_params = std::make_unique<EngineInitParams>(1 + i,
                                                                       plan.module_configs[i],
                                                                       par_cfg,
                                                                       runtime_config_,
                                                                       pd_cfg,
                                                                       ConcurrencyConfig{},
                                                                       FMHAConfig{},
                                                                       kv_cache_config_,
                                                                       ProfilingDebugLoggingConfig{},
                                                                       hw_cfg,
                                                                       MoeConfig{},
                                                                       sp_config,
                                                                       CacheStoreConfig{},
                                                                       MiscellaneousConfig{},
                                                                       ArpcConfig{},
                                                                       GrpcConfig{},
                                                                       VitConfig{},
                                                                       std::move(*draft_weights),
                                                                       py::none(),
                                                                       py::none());
                mtp_model_params->push_back(std::move(draft_params));
            }
        }
        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            sp_type, static_cast<size_t>(gen_num_per_cycle), std::move(mtp_model_params));

        if (!is_pp) {
            mtp_executor_ = std::make_unique<MtpExecutor>(
                target_params, propose_params, cache_manager_, static_cast<int32_t>(cache_cfg.groupNums()), false);
        } else {
            pipe_ = std::make_shared<BidirectionalPipe>();

            // Stage 0 (first stage): C++ plan builder + pass-through activations + result dispatcher.
            ParallelismConfig stage0_par     = par_cfg;
            stage0_par.pp_rank               = 0;
            stage0_par.world_rank            = 0;
            ModelConfig stage0_cfg           = model_config_;
            stage0_cfg.num_layers            = 1;
            setDefaultMhaDescs(stage0_cfg);
            auto stage0_cache_cfg = CacheConfigCreator::createConfig(
                stage0_cfg, stage0_par, kv_cache_config_, cache_sp_config, nullptr, false, false);
            const uint32_t s0_blocks = CacheConfigCreator::computeLocalBlockNum(
                stage0_cache_cfg, stage0_cfg, runtime_config_, kv_cache_config_, stage0_par, std::nullopt, cache_sp_config);
            stage0_cache_cfg.finalizeBlockNums(s0_blocks, runtime_config_);
            stage0_cache_manager_ = std::make_shared<KVCacheManager>(
                stage0_cache_cfg, false, nullptr, kv_cache_config_, stage0_par, runtime_config_);
            RTP_LLM_CHECK_WITH_INFO(stage0_cache_manager_->init(), "PP stage0 cache_manager init failed");
            stage0_resource_context_.cache_manager = stage0_cache_manager_;
            stage0_resource_context_.reuse_cache   = reuse_cache;
            stage0_resource_context_.role_type     = role_type;

            auto stage0_weights = buildSyntheticWeights(vocab_size, hidden_size, 1, {});
            EngineInitParams stage0_params(0,
                                           model_config_,
                                           stage0_par,
                                           runtime_config_,
                                           pd_cfg,
                                           ConcurrencyConfig{},
                                           FMHAConfig{},
                                           kv_cache_config_,
                                           ProfilingDebugLoggingConfig{},
                                           hw_cfg,
                                           MoeConfig{},
                                           sp_config,
                                           CacheStoreConfig{},
                                           MiscellaneousConfig{},
                                           ArpcConfig{},
                                           GrpcConfig{},
                                           VitConfig{},
                                           std::move(*stage0_weights),
                                           py::none(),
                                           py::none());

            pp_stage0_ = std::make_unique<PPExecutor>(
                stage0_params, stage0_cache_manager_, false, nullptr, nullptr, nullptr);
            pp_stage0_->setModel(std::make_unique<PassThroughStage0Model>(hidden_size));
            pp_stage0_->transport_ = std::make_unique<StageEndpointPPTransport>(pipe_, /*is_first_stage=*/true);

            pp_stage1_ = std::make_unique<PPExecutor>(
                target_params, cache_manager_, false, nullptr, nullptr, propose_params.get());
            pp_stage1_->transport_ = std::make_unique<StageEndpointPPTransport>(pipe_, /*is_first_stage=*/false);
        }
    }

    ~SpeculativeHarnessSession() {
        close();
    }

    void close() {
        if (closed_) {
            return;
        }
        closed_ = true;
        if (pipe_) {
            pipe_->closeAll();
        }
        pp_stage0_.reset();
        pp_stage1_.reset();
        mtp_executor_.reset();
        cache_manager_.reset();
        stage0_cache_manager_.reset();
    }

    py::dict run_batch_requests(py::list requests, int64_t max_steps) {
        const bool is_pp = (executor_kind_ == "pp");
        const auto& stream_res_ctx = is_pp ? stage0_resource_context_ : resource_context_;

        std::list<GenerateStreamPtr> streams;
        std::vector<GenerateStreamPtr> stream_vec;
        std::vector<int64_t> prompt_lens;

        for (auto item : requests) {
            py::dict req = item.cast<py::dict>();
            auto input_ids = req["input_ids"].cast<std::vector<int32_t>>();
            prompt_lens.push_back(static_cast<int64_t>(input_ids.size()));
            int32_t max_new_tokens = req.contains("max_new_tokens") ? req["max_new_tokens"].cast<int32_t>() : 4;
            bool do_sample         = req.contains("do_sample") ? req["do_sample"].cast<bool>() : false;
            float temperature      = req.contains("temperature") ? req["temperature"].cast<float>() : 1.0f;
            int32_t top_k          = req.contains("top_k") ? req["top_k"].cast<int32_t>() : 1;
            float top_p            = req.contains("top_p") ? req["top_p"].cast<float>() : 1.0f;
            bool force_sp_accept   = req.contains("force_sp_accept") ? req["force_sp_accept"].cast<bool>() : false;
            std::vector<std::vector<int32_t>> stop_words_list;
            if (req.contains("stop_words_list") && !req["stop_words_list"].is_none()) {
                stop_words_list = req["stop_words_list"].cast<std::vector<std::vector<int32_t>>>();
            }
            std::optional<std::vector<int32_t>> mm_locs;
            if (req.contains("mm_locs") && !req["mm_locs"].is_none()) {
                mm_locs = req["mm_locs"].cast<std::vector<int32_t>>();
            }
            std::optional<std::vector<int32_t>> text_tokens_mask;
            if (req.contains("text_tokens_mask") && !req["text_tokens_mask"].is_none()) {
                text_tokens_mask = req["text_tokens_mask"].cast<std::vector<int32_t>>();
            }
            std::optional<std::vector<torch::Tensor>> mm_features;
            if (req.contains("multimodal_features") && !req["multimodal_features"].is_none()) {
                mm_features = req["multimodal_features"].cast<std::vector<torch::Tensor>>();
            }
            std::optional<std::vector<torch::Tensor>> mm_extra_input;
            if (req.contains("mm_extra_input") && !req["mm_extra_input"].is_none()) {
                mm_extra_input = req["mm_extra_input"].cast<std::vector<torch::Tensor>>();
            }

            auto query = makeGenerateInput(next_request_id_++,
                                           input_ids,
                                           max_new_tokens,
                                           do_sample,
                                           temperature,
                                           top_k,
                                           top_p,
                                           stop_words_list,
                                           mm_locs,
                                           text_tokens_mask,
                                           mm_features,
                                           mm_extra_input,
                                           force_sp_accept,
                                           reuse_cache_);
            if (mm_features.has_value() && !mm_features->empty()
                && !query->mm_position_ids.has_value()) {
                if (model_config_.mm_model_config.mm_position_ids_style == 2) {
                    // PositionIdsStyle::MROPE expects [flen, 3] per multimodal feature
                    std::vector<torch::Tensor> mm_pos;
                    mm_pos.reserve(mm_features->size());
                    for (const auto& feat : *mm_features) {
                        const int64_t flen = feat.size(0);
                        mm_pos.push_back(torch::arange(flen, torch::kInt32)
                                             .unsqueeze(1)
                                             .expand({flen, 3})
                                             .contiguous());
                    }
                    query->mm_position_ids = std::move(mm_pos);
                } else if (model_config_.mm_model_config.mm_position_ids_style == 1) {
                    // PositionIdsStyle::MMWITHTAG expects 1D [flen] per multimodal feature
                    std::vector<torch::Tensor> mm_pos;
                    mm_pos.reserve(mm_features->size());
                    for (const auto& feat : *mm_features) {
                        mm_pos.push_back(torch::arange(feat.size(0), torch::kInt32));
                    }
                    query->mm_position_ids = std::move(mm_pos);
                }
            }
            RuntimeConfig stream_rt_cfg = runtime_config_;
            if (mm_features.has_value() && !mm_features->empty()) {
                // Keep GenerateStream constructor compatible with origin/main's
                // production guard against multimodal + scheduler chunking; this
                // executor harness drives chunk boundaries directly below.
                stream_rt_cfg.fifo_scheduler_config.prefill_chunk_size = 0;
            }
            auto stream = std::make_shared<NormalGenerateStream>(
                query, model_config_, stream_rt_cfg, stream_res_ctx, nullptr);
            stream->generate_status_->status = StreamState::RUNNING;
            if (prefill_chunk_size_ > 0) {
                stream->setChunkSize(static_cast<int>(prefill_chunk_size_));
            }
            auto init_status = stream->initKVBlock();
            RTP_LLM_CHECK_WITH_INFO(init_status.ok(), "initKVBlock failed: %s", init_status.ToString().c_str());
            streams.push_back(stream);
            stream_vec.push_back(stream);
        }

        int64_t step_count = 0;
        while (step_count < max_steps) {
            std::list<GenerateStreamPtr> active_streams;
            for (const auto& s : streams) {
                if (!s->isFinished() && !s->hasError()) {
                    if (!s->isContextStream()) {
                        auto incr_status = s->streamCacheResource().incrKVBlock();
                        RTP_LLM_CHECK_WITH_INFO(
                            incr_status.ok(), "incrKVBlock failed: %s", incr_status.ToString().c_str());
                    }
                    active_streams.push_back(s);
                }
            }
            if (active_streams.empty()) {
                break;
            }
            ScheduleOutput sched;
            sched.streams = active_streams;

            if (!is_pp) {
                auto st = mtp_executor_->process(sched);
                RTP_LLM_CHECK_WITH_INFO(st.ok(), "MtpExecutor::process failed: %s", st.ToString().c_str());
            } else {
                for (const auto& s : active_streams) {
                    s->setPPInflight();
                }
                auto st0 = pp_stage0_->process(sched);
                RTP_LLM_CHECK_WITH_INFO(st0.ok(), "PPExecutor stage0::process failed: %s", st0.ToString().c_str());
                auto st1 = pp_stage1_->process(ScheduleOutput{});
                RTP_LLM_CHECK_WITH_INFO(st1.ok(), "PPExecutor stage1::process failed: %s", st1.ToString().c_str());
                {
                    py::gil_scoped_release nogil;
                    pp_stage0_->drainPendingResults();
                }
            }
            for (const auto& s : active_streams) {
                s->moveToNext();
            }
            ++step_count;
        }

        py::list results;
        for (size_t i = 0; i < stream_vec.size(); ++i) {
            const auto& s = stream_vec[i];
            auto        all_tokens = s->getCompleteTokenIds()->completeTokenIdsVec(0);
            std::vector<int32_t> generated;
            if (static_cast<int64_t>(all_tokens.size()) > prompt_lens[i]) {
                generated.assign(all_tokens.begin() + prompt_lens[i], all_tokens.end());
            }
            py::dict entry;
            entry["token_ids"]        = all_tokens;
            entry["generated_tokens"] = generated;
            entry["finished"]         = s->isFinished();
            entry["has_error"]        = s->hasError();
            entry["error_info"]       = s->statusInfo().ToString();
            entry["seq_length"]       = s->seqLength();
            if (auto sp_buf = s->getSPOutputBuffer(); sp_buf && sp_buf->tokens.defined()) {
                auto t = sp_buf->tokens.cpu().contiguous().reshape({-1});
                entry["sp_propose_tokens"] =
                    std::vector<int32_t>(t.data_ptr<int32_t>(), t.data_ptr<int32_t>() + t.numel());
            } else {
                entry["sp_propose_tokens"] = std::vector<int32_t>{};
            }
            results.append(std::move(entry));
            s->releaseResource();
        }

        py::dict out;
        out["requests"]   = std::move(results);
        out["step_count"] = step_count;
        return out;
    }

    py::dict run_request(std::vector<int32_t>                   input_ids,
                         int32_t                                max_new_tokens,
                         bool                                   do_sample,
                         float                                  temperature,
                         int32_t                                top_k,
                         float                                  top_p,
                         std::vector<std::vector<int32_t>>      stop_words_list,
                         std::optional<std::vector<int32_t>>    mm_locs,
                         std::optional<std::vector<int32_t>>    text_tokens_mask,
                         std::optional<std::vector<torch::Tensor>> mm_features,
                         std::optional<std::vector<torch::Tensor>> mm_extra_input,
                         bool                                   force_sp_accept,
                         int64_t                                max_steps) {
        py::dict req;
        req["input_ids"]       = std::move(input_ids);
        req["max_new_tokens"]  = max_new_tokens;
        req["do_sample"]       = do_sample;
        req["temperature"]     = temperature;
        req["top_k"]           = top_k;
        req["top_p"]           = top_p;
        req["stop_words_list"] = std::move(stop_words_list);
        req["force_sp_accept"] = force_sp_accept;
        if (mm_locs.has_value()) {
            req["mm_locs"] = *mm_locs;
        }
        if (text_tokens_mask.has_value()) {
            req["text_tokens_mask"] = *text_tokens_mask;
        }
        if (mm_features.has_value()) {
            req["multimodal_features"] = *mm_features;
        }
        if (mm_extra_input.has_value()) {
            req["mm_extra_input"] = *mm_extra_input;
        }
        py::list reqs;
        reqs.append(req);
        py::dict batch_out = run_batch_requests(reqs, max_steps);
        py::dict single    = batch_out["requests"].cast<py::list>()[0].cast<py::dict>();
        single["step_count"] = batch_out["step_count"];
        return single;
    }

private:
    std::string                      executor_kind_;
    SpeculativeType                  sp_type_;
    int64_t                          gen_num_per_cycle_;
    int64_t                          prefill_chunk_size_;
    bool                             reuse_cache_;
    bool                             closed_{false};
    int64_t                          next_request_id_{1};
    ModelConfig                      model_config_;
    RuntimeConfig                    runtime_config_;
    KVCacheConfig                    kv_cache_config_;
    ResourceContext                  resource_context_;
    ResourceContext                  stage0_resource_context_;
    std::shared_ptr<KVCacheManager>  cache_manager_;
    std::shared_ptr<KVCacheManager>  stage0_cache_manager_;
    std::unique_ptr<MtpExecutor>     mtp_executor_;
    std::shared_ptr<BidirectionalPipe> pipe_;
    std::unique_ptr<PPExecutor>      pp_stage0_;
    std::unique_ptr<PPExecutor>      pp_stage1_;
};

py::dict runPyWrappedModelForward(py::object          py_model,
                                  int64_t             vocab_size,
                                  int64_t             hidden_size,
                                  torch::Tensor       combo_tokens,
                                  torch::Tensor       input_lengths,
                                  torch::Tensor       prefix_lengths,
                                  torch::Tensor       sequence_lengths,
                                  torch::Tensor       combo_position_ids,
                                  torch::Tensor       lm_output_indexes,
                                  torch::Tensor       input_hiddens,
                                  bool                is_target_verify,
                                  bool                use_spec_decoding,
                                  bool                allow_cuda_graph,
                                  int64_t             position_id_len_factor,
                                  torch::Tensor       lm_head_weight,
                                  bool                need_all_logits) {
    ensureRuntimeReady(0);

    ModelConfig cfg;
    cfg.vocab_size                                = vocab_size;
    cfg.input_vocab_size                          = vocab_size;
    cfg.hidden_size                               = hidden_size;
    cfg.num_layers                                = 1;
    cfg.max_seq_len                               = 128;
    cfg.data_type                                 = DataType::TYPE_BF16;
    cfg.norm_type                                 = NormType::rmsnorm;
    cfg.attn_config.head_num                      = 2;
    cfg.attn_config.kv_head_num                   = 2;
    cfg.attn_config.size_per_head                 = std::max<int64_t>(1, hidden_size / 2);
    cfg.attn_config.tokens_per_block              = 64;
    cfg.attn_config.kernel_tokens_per_block       = 64;
    cfg.attn_config.rope_config.index_factor      = static_cast<int>(position_id_len_factor);
    setDefaultMhaDescs(cfg);

    if (py::hasattr(py_model, "config")) {
        py::object py_cfg = py_model.attr("config");
        if (!py_cfg.is_none() && py::hasattr(py_cfg, "attn_config")) {
            py::object py_attn = py_cfg.attr("attn_config");
            if (!py_attn.is_none() && py::hasattr(py_attn, "kernel_tokens_per_block")) {
                py::object py_k_tpb = py_attn.attr("kernel_tokens_per_block");
                if (!py_k_tpb.is_none()) {
                    const int64_t k_tpb = py_k_tpb.cast<int64_t>();
                    if (k_tpb <= 0) {
                        throw std::invalid_argument(
                            "runPyWrappedModelForward requires py_model.config.attn_config.kernel_tokens_per_block > 0 "
                            "(set kv_cache_config.seq_size_per_block before EngineConfig.create)");
                    }
                }
            }
        }
    }

    ParallelismConfig par_cfg;
    RuntimeConfig     rt_cfg;
    rt_cfg.max_generate_batch_size                      = 16;
    rt_cfg.fifo_scheduler_config.max_context_batch_size = 16;
    rt_cfg.reserve_runtime_mem_mb                       = 256;
    HWKernelConfig hw_cfg;
    hw_cfg.enable_cuda_graph = allow_cuda_graph;

    KVCacheConfig                          kv_cfg;
    std::shared_ptr<KVCacheManager>        cache_mgr;
    std::optional<GroupedCacheLayerLayout> kv_layout;
    int64_t                                kernel_block_table_width = 0;
    if (allow_cuda_graph) {
        kv_cfg.test_block_num            = 64;
        kv_cfg.seq_size_per_block        = 64;
        kv_cfg.kernel_seq_size_per_block = 64;
        kv_cfg.enable_device_cache       = true;
        SpeculativeExecutionConfig sp_cfg;
        auto cache_cfg = CacheConfigCreator::createConfig(
            cfg, par_cfg, kv_cfg, sp_cfg, nullptr, /*is_mtp=*/false, /*is_eagle=*/false);
        const uint32_t block_num = CacheConfigCreator::computeLocalBlockNum(
            cache_cfg, cfg, rt_cfg, kv_cfg, par_cfg, std::nullopt, sp_cfg);
        cache_cfg.finalizeBlockNums(block_num, rt_cfg);
        cache_mgr = std::make_shared<KVCacheManager>(cache_cfg, false, nullptr, kv_cfg, par_cfg, rt_cfg);
        RTP_LLM_CHECK_WITH_INFO(cache_mgr->init(), "runPyWrappedModelForward KVCacheManager::init failed");
        kv_layout = cache_mgr->getMainModelGroupedCacheLayerLayout();
        kernel_block_table_width = CudaGraphRunner::captureKernelBlockTableWidth(
            kv_layout->topology(), static_cast<size_t>(cfg.max_seq_len), /*max_reserved_step=*/0);
    }

    auto weights = buildSyntheticWeights(vocab_size, hidden_size, 1, lm_head_weight);
    auto desc    = Executor::genModelDescription(cfg, par_cfg, EPLBConfig{}, MoeConfig{});
    GptModelInitParams init_params{*weights,
                                   desc,
                                   kv_layout,
                                   0,
                                   par_cfg,
                                   hw_cfg,
                                   ProfilingDebugLoggingConfig{},
                                   rt_cfg,
                                   ConcurrencyConfig{},
                                   SpeculativeExecutionConfig{},
                                   cfg.max_seq_len,
                                   cfg.hidden_size,
                                   cache_mgr,
                                   std::nullopt,
                                   1};
    init_params.owns_py_model            = false;
    init_params.kernel_block_table_width = kernel_block_table_width;

    PyWrappedModel wrapped(init_params,
                           std::move(py_model),
                           /*is_prefill_cuda_graph_mode=*/false,
                           /*use_spec_decoding=*/use_spec_decoding,
                           PyModelRole::STANDARD,
                           /*allow_cuda_graph=*/allow_cuda_graph);

    auto to_pinned_i32 = [](const torch::Tensor& t) -> torch::Tensor {
        if (!t.defined()) {
            return torch::Tensor();
        }
        return t.to(torch::kCPU, torch::kInt32).contiguous().pin_memory();
    };
    GptModelInputs inputs;
    inputs.combo_tokens         = to_pinned_i32(combo_tokens);
    inputs.input_lengths        = to_pinned_i32(input_lengths);
    inputs.prefix_lengths       = to_pinned_i32(prefix_lengths);
    inputs.sequence_lengths     = to_pinned_i32(sequence_lengths);
    inputs.combo_position_ids   = to_pinned_i32(combo_position_ids);
    inputs.lm_output_indexes    = to_pinned_i32(lm_output_indexes);
    inputs.last_hidden_states   = input_hiddens;
    inputs.is_target_verify     = is_target_verify;
    inputs.need_all_logits      = need_all_logits;

    auto out = wrapped.forward(inputs);
    py::dict res;
    res["logits"]                   = out.logits;
    res["all_hidden_states"]        = out.all_hidden_states;
    res["hidden_states"]            = out.hidden_states;
    res["mtp_target_hidden_states"] = out.mtp_target_hidden_states;
    return res;
}

py::dict runMultimodalDraftPrepParity(std::vector<int32_t>                   input_ids,
                                      std::vector<int32_t>                   text_tokens_mask,
                                      int32_t                                mm_loc,
                                      torch::Tensor                          mm_feature,
                                      torch::Tensor                          mm_extra,
                                      int32_t                                chunk_size,
                                      int32_t                                sampled_tail_token,
                                      int64_t                                position_id_len_factor) {
    ensureRuntimeReady(0);

    ModelConfig cfg;
    cfg.max_seq_len                               = 2048;
    cfg.vocab_size                                = 256;
    cfg.num_layers                                = 1;
    cfg.mm_model_config.is_multimodal             = true;
    cfg.has_positional_encoding                   = true;
    cfg.mm_model_config.mm_position_ids_style     = (position_id_len_factor == 3) ? 2 : 0;
    cfg.attn_config.rope_config.index_factor      = static_cast<int>(position_id_len_factor);
    cfg.attn_config.tokens_per_block              = 4;
    cfg.attn_config.kernel_tokens_per_block       = 4;

    RuntimeConfig rt_cfg;
    rt_cfg.fifo_scheduler_config.prefill_chunk_size = chunk_size;

    CacheConfig cache_cfg = test::makeSimpleMhaCacheConfig(1, 32, 4, DataType::TYPE_FP16);
    auto cache_mgr = std::make_shared<KVCacheManager>(cache_cfg, false, nullptr, KVCacheConfig{}, ParallelismConfig{}, rt_cfg);
    RTP_LLM_CHECK_WITH_INFO(cache_mgr->init(), "mm parity cache_mgr init failed");

    ResourceContext res_ctx;
    res_ctx.cache_manager = cache_mgr;

    SpeculativeExecutionConfig sp_cfg;
    sp_cfg.type              = SP_TYPE_MTP;
    sp_cfg.gen_num_per_cycle = 1;

    MtpBatchStreamProcessor mtp_proc(cfg, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache_cfg, sp_cfg, false);
    PPBatchStreamProcessor  pp_proc(cfg, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache_cfg, sp_cfg, false);

    auto make_stream = [&]() {
        RuntimeConfig stream_rt_cfg = rt_cfg;
        stream_rt_cfg.fifo_scheduler_config.prefill_chunk_size = 0;
        auto q                 = std::make_shared<GenerateInput>();
        q->request_id          = 1;
        q->input_ids           = torch::tensor(input_ids, torch::kInt32);
        q->generate_config     = std::make_shared<GenerateConfig>();
        q->mm_locs             = torch::tensor({mm_loc}, torch::kInt32);
        q->text_tokens_mask    = torch::tensor(text_tokens_mask, torch::kInt32);
        q->multimodal_features = std::vector<torch::Tensor>{mm_feature.clone()};
        q->mm_extra_input      = std::vector<torch::Tensor>{mm_extra.clone()};
        if (position_id_len_factor == 3) {
            const int64_t flen = mm_feature.size(0);
            q->mm_position_ids = std::vector<torch::Tensor>{
                torch::arange(flen, torch::kInt32).unsqueeze(1).expand({flen, 3}).contiguous()};
        }
        auto stream            = std::make_shared<NormalGenerateStream>(q, cfg, stream_rt_cfg, res_ctx, nullptr);
        RTP_LLM_CHECK_WITH_INFO(stream->initKVBlock().ok(), "mm parity initKVBlock failed");
        auto sp_buf            = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buf->tokens         = torch::tensor({-1, -1}, torch::kInt32).reshape({1, 2});
        stream->setSPOutputBuffer(sp_buf);
        stream->generate_status_->status = StreamState::RUNNING;
        if (chunk_size > 0) {
            stream->setChunkSize(chunk_size);
        }
        return stream;
    };

    auto to_dict = [](const GptModelInputs& inp) {
        py::dict d;
        auto to_cpu = [](const torch::Tensor& t) -> py::object {
            if (!t.defined()) {
                return py::none();
            }
            return py::cast(t.cpu().contiguous());
        };
        d["combo_tokens"]          = to_cpu(inp.combo_tokens);
        d["combo_position_ids"]    = to_cpu(inp.combo_position_ids);
        d["text_tokens_mask"]      = to_cpu(inp.text_tokens_mask);
        d["combo_tokens_type_ids"] = to_cpu(inp.combo_tokens_type_ids);
        d["mm_features_locs"]      = to_cpu(inp.mm_features_locs);
        d["mm_features_spans"]     = to_cpu(inp.mm_features_spans);
        d["input_lengths"]         = to_cpu(inp.input_lengths);
        py::list feats;
        if (inp.multimodal_features.has_value()) {
            for (const auto& f : *inp.multimodal_features) {
                feats.append(f.cpu().contiguous());
            }
        }
        d["multimodal_features"] = feats;
        py::list extras;
        if (inp.mm_extra_input.has_value()) {
            for (const auto& e : *inp.mm_extra_input) {
                extras.append(e.cpu().contiguous());
            }
        }
        d["mm_extra_input"] = extras;
        return d;
    };

    // 1. MtpBatchStreamProcessor
    py::dict mtp_res;
    {
        auto         s = make_stream();
        StreamGroups groups({s});
        TensorHolder gather_holder;
        auto         gathered = mtp_proc.gatherModelInput(groups, gather_holder);
        RTP_LLM_CHECK_WITH_INFO(gathered.ok(), "mtp gatherModelInput failed");
        GptModelInputs  inp = std::move(gathered.value());
        GptModelOutputs out;
        SamplerOutput   sampled;
        sampled.token_ids = torch::tensor({{sampled_tail_token}}, torch::kInt32);
        TensorHolder draft_holder;
        mtp_proc.updatePrefillPostDraftModelInput(groups, inp, out, sampled, draft_holder);
        mtp_res = to_dict(inp);
        s->releaseResource();
    }

    // 2. PPBatchStreamProcessor
    py::dict pp_res;
    {
        auto                                   s = make_stream();
        StreamGroups                           groups({s});
        TensorHolder                           plan_holder;
        std::unordered_map<RequestId, int32_t> hist_lens;
        auto plan_or = pp_proc.gatherExecutionPlan(groups, {}, false, hist_lens, plan_holder);
        RTP_LLM_CHECK_WITH_INFO(plan_or.ok(), "pp gatherExecutionPlan failed");
        auto&          plan          = plan_or.value();
        GptModelInputs inp           = plan.model_input;
        auto           sampled       = plan.sampling_plan.request_ids.numel() > 0 ?
                                           torch::tensor({{sampled_tail_token}}, torch::kInt32) :
                                           torch::Tensor();
        TensorHolder   draft_holder;
        pp_proc.prepareDraftPrefillAfterTargetPrefill(
            inp,
            torch::Tensor(),
            sampled,
            plan.draft_next_position_ids,
            draft_holder,
            plan.middle_chunk_boundary_tokens,
            plan.has_middle_chunk,
            plan.draft_shifted_multimodal);
        pp_res = to_dict(inp);
        s->releaseResource();
    }

    py::dict out;
    out["mtp"] = mtp_res;
    out["pp"]  = pp_res;
    return out;
}

}  // namespace rtp_llm::e2e_test

PYBIND11_MODULE(libth_e2e_speculative_harness, m) {
    m.doc() = "E2E speculative execution harness (reuses PyOpDefs/ExecOps from librtp_compute_ops)";
    m.def("init_runtime",
          [](size_t device_id) { rtp_llm::e2e_test::ensureRuntimeReady(device_id); },
          py::arg("device_id") = 0);

    py::class_<rtp_llm::e2e_test::SpeculativeHarnessSession>(m, "SpeculativeHarnessSession")
        .def(py::init<py::object,
                      py::object,
                      rtp_llm::SpeculativeType,
                      std::string,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      int64_t,
                      bool,
                      bool,
                      bool,
                      int64_t,
                      int64_t,
                      rtp_llm::RoleType,
                      int64_t,
                      int64_t,
                      int64_t,
                      torch::Tensor,
                      torch::Tensor,
                      int64_t,
                      bool,
                      std::string,
                      std::string,
                      int64_t,
                      bool,
                      bool,
                      torch::Tensor>(),
             py::arg("target_py_model"),
             py::arg("draft_py_model"),
             py::arg("sp_type"),
             py::arg("executor_kind")              = "mtp",
             py::arg("gen_num_per_cycle")          = 2,
             py::arg("vocab_size")                 = 128,
             py::arg("hidden_size")                = 64,
             py::arg("target_num_layers")          = 2,
             py::arg("draft_num_layers")           = 1,
             py::arg("num_heads")                  = 4,
             py::arg("kv_head_num")                = 4,
             py::arg("size_per_head")              = 16,
             py::arg("tokens_per_block")           = 4,
             py::arg("max_seq_len")                = 128,
             py::arg("dspark_mask_token_id")       = 7,
             py::arg("dspark_sample_from_anchor")  = true,
             py::arg("allow_cuda_graph")           = false,
             py::arg("is_multimodal")              = false,
             py::arg("position_id_len_factor")     = 1,
             py::arg("mm_position_ids_style")      = 0,
             py::arg("role_type")                  = rtp_llm::RoleType::PDFUSION,
             py::arg("eos_token_id")               = 127,
             py::arg("hc_mult")                    = 1,
             py::arg("draft_vocab_size")           = 0,
             py::arg("target_lm_head_weight")      = torch::Tensor(),
             py::arg("draft_lm_head_weight")       = torch::Tensor(),
             py::arg("prefill_chunk_size")         = 0,
             py::arg("reuse_cache")                = false,
             py::arg("target_model_type")          = "generic_target",
             py::arg("draft_model_type")           = "generic_draft",
             py::arg("indexer_topk")               = 0,
             py::arg("is_sparse")                  = false,
             py::arg("has_positional_encoding")    = false,
             py::arg("d2t_map")                    = torch::Tensor())
        .def("run_request",
             &rtp_llm::e2e_test::SpeculativeHarnessSession::run_request,
             py::arg("input_ids"),
             py::arg("max_new_tokens")    = 4,
             py::arg("do_sample")         = false,
             py::arg("temperature")       = 1.0f,
             py::arg("top_k")             = 1,
             py::arg("top_p")             = 1.0f,
             py::arg("stop_words_list")   = std::vector<std::vector<int32_t>>{},
             py::arg("mm_locs")           = std::nullopt,
             py::arg("text_tokens_mask")  = std::nullopt,
             py::arg("mm_features")       = std::nullopt,
             py::arg("mm_extra_input")    = std::nullopt,
             py::arg("force_sp_accept")   = false,
             py::arg("max_steps")         = 16)
        .def("run_batch_requests",
             &rtp_llm::e2e_test::SpeculativeHarnessSession::run_batch_requests,
             py::arg("requests"),
             py::arg("max_steps") = 16)
        .def("close", &rtp_llm::e2e_test::SpeculativeHarnessSession::close);

    m.def("run_py_wrapped_model_forward",
          &rtp_llm::e2e_test::runPyWrappedModelForward,
          py::arg("py_model"),
          py::arg("vocab_size"),
          py::arg("hidden_size"),
          py::arg("combo_tokens"),
          py::arg("input_lengths"),
          py::arg("prefix_lengths"),
          py::arg("sequence_lengths"),
          py::arg("combo_position_ids")    = torch::Tensor(),
          py::arg("lm_output_indexes")     = torch::Tensor(),
          py::arg("input_hiddens")         = torch::Tensor(),
          py::arg("is_target_verify")      = false,
          py::arg("use_spec_decoding")     = false,
          py::arg("allow_cuda_graph")      = false,
          py::arg("position_id_len_factor") = 1,
          py::arg("lm_head_weight")        = torch::Tensor(),
          py::arg("need_all_logits")       = false);

    m.def("run_multimodal_draft_prep_parity",
          &rtp_llm::e2e_test::runMultimodalDraftPrepParity,
          py::arg("input_ids"),
          py::arg("text_tokens_mask"),
          py::arg("mm_loc"),
          py::arg("mm_feature"),
          py::arg("mm_extra"),
          py::arg("chunk_size")            = 0,
          py::arg("sampled_tail_token")    = 30,
          py::arg("position_id_len_factor") = 1);
}
