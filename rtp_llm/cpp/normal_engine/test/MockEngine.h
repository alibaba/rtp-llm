#pragma once

#include <array>
#include <c10/core/ScalarType.h>
#include <c10/util/Half.h>
#include <cstring>
#include <functional>
#include <memory>
#include "c10/util/intrusive_ptr.h"
#include "torch/all.h"

#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/WeightsConverter.h"
#include "rtp_llm/cpp/cache/KVCacheSpecDesc.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/models/models_weight/W.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

using namespace std;
namespace W = rtp_llm::W;

namespace rtp_llm {

// token count, first-row prefix length, row count
using ForwardShape = std::array<int64_t, 3>;

// Mock model that returns random logits for testing NormalEngine without Python
class MockModel: public ModelBase {
public:
    using ForwardHook = std::function<void(const GptModelInputs&)>;

    MockModel(size_t vocab_size, ForwardHook forward_hook = {}):
        vocab_size_(vocab_size), forward_hook_(std::move(forward_hook)) {}

    MockModel(size_t vocab_size, std::shared_ptr<std::vector<ForwardShape>> forward_shapes):
        vocab_size_(vocab_size), forward_shapes_(std::move(forward_shapes)) {}

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        if (forward_hook_) {
            forward_hook_(inputs);
        }
        if (forward_shapes_) {
            const int64_t prefix = inputs.prefix_lengths.defined() && inputs.prefix_lengths.numel() > 0 ?
                                       inputs.prefix_lengths.data_ptr<int32_t>()[0] :
                                       -1;
            forward_shapes_->push_back({inputs.combo_tokens.numel(), prefix, inputs.input_lengths.numel()});
        }
        GptModelOutputs outputs;
        if (inputs.skip_lm_head) {
            return outputs;
        }
        // lm_output_indexes tells us how many logits rows to produce
        int64_t num_tokens = inputs.lm_output_indexes.defined() ? inputs.lm_output_indexes.size(0) : 1;
        outputs.logits     = torch::randn({num_tokens, (int64_t)vocab_size_},
                                      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        return outputs;
    }

private:
    size_t                                     vocab_size_;
    ForwardHook                                forward_hook_;
    std::shared_ptr<std::vector<ForwardShape>> forward_shapes_;
};

struct CustomConfig {
    bool                                       reuse_cache         = false;
    bool                                       enable_device_cache = true;
    DataType                                   kv_cache_data_type  = DataType::TYPE_FP16;
    RoleType                                   role_type           = RoleType::PDFUSION;
    std::map<std::string, std::vector<int>>    multi_task_prompt_tokens;
    std::vector<int64_t>                       output_vocab_ids;  // non-empty enables output-vocab pruning
    std::vector<std::vector<int64_t>>       output_vocab_groups;
    bool                                       prefill_cp_enabled             = false;
    bool                                       speculative_enabled            = false;
    bool                                       warm_up_with_loss              = false;
    int                                        output_dispatcher_worker_count = 0;
    bool                                       warm_up                        = false;
    bool                                       enable_ffn_disaggregate        = false;
    int                                        prefill_chunk_size             = 0;
    int64_t                                    max_context_batch_size         = 128;
    std::shared_ptr<std::vector<ForwardShape>> forward_shapes;
    int                                        tokens_per_block          = 2;
    bool                                       enable_batch_record       = false;
    double                                     record_decode_sample_rate = 1.0;
};

inline void setDefaultMhaKVCacheSpecDescs(rtp_llm::ModelConfig& model_config) {
    model_config.kv_cache_spec_descs.assign(static_cast<size_t>(model_config.num_layers),
                                            {KVCacheSpecDesc{"full", KVCacheSpecType::MultiHeadAttention}});
}

rtp_llm::EngineInitParams createEngineInitParams(const CustomConfig&     config,
                                                 rtp_llm::ModelConfig&   model_config,
                                                 rtp_llm::RuntimeConfig& runtime_config,
                                                 rtp_llm::KVCacheConfig& kv_cache_config) {
    model_config.attn_config.head_num                           = 2;
    model_config.attn_config.size_per_head                      = 64;
    model_config.num_layers                                     = 2;
    model_config.max_seq_len                                    = 20;
    model_config.vocab_size                                     = 100;
    model_config.hidden_size                                    = 128;
    model_config.attn_config.kv_head_num                        = 2;
    model_config.activation_type                                = ActivationType::Silu;
    kv_cache_config.test_block_num                              = 100;
    kv_cache_config.reuse_cache                                 = config.reuse_cache;
    kv_cache_config.enable_device_cache                         = config.enable_device_cache;
    kv_cache_config.multi_task_prompt_tokens                    = config.multi_task_prompt_tokens;
    runtime_config.max_generate_batch_size                      = 128;
    runtime_config.fifo_scheduler_config.max_context_batch_size = config.max_context_batch_size;
    runtime_config.fifo_scheduler_config.max_batch_tokens_size  = 4096;
    runtime_config.fifo_scheduler_config.prefill_chunk_size     = config.prefill_chunk_size;
    runtime_config.warm_up                                      = config.warm_up;
    runtime_config.warm_up_with_loss                            = config.warm_up_with_loss;
    model_config.attn_config.kv_cache_dtype =
        config.kv_cache_data_type == DataType::TYPE_FP8_E4M3 ? KvCacheDataType::FP8 : KvCacheDataType::BASE;
    model_config.special_tokens.eos_token_id = -1;  // never eos
    setDefaultMhaKVCacheSpecDescs(model_config);

    const size_t inter_size = 512;
    // inter_size is now calculated in ModelDeployWeightInfo, not in ModelConfig
    model_config.attn_config.tokens_per_block        = config.tokens_per_block;
    model_config.attn_config.kernel_tokens_per_block = config.tokens_per_block;
    kv_cache_config.seq_size_per_block               = model_config.attn_config.tokens_per_block;
    kv_cache_config.kernel_seq_size_per_block        = model_config.attn_config.kernel_tokens_per_block;
    runtime_config.reserve_runtime_mem_mb            = 1024;
    const size_t hidden_units                        = 128;

    auto opts = torch::TensorOptions().dtype(torch::kHalf).device(torch::kCUDA);

    // Create a CUDA tensor filled with 0.001 as the backing data for all weights
    auto data = (torch::ones({(long)(inter_size * inter_size)}, torch::TensorOptions().dtype(torch::kHalf)) * 0.001)
                    .to(torch::kCUDA);
    auto data_ptr = data.data_ptr();

    auto make_weight = [&](std::vector<int64_t> shape) -> torch::Tensor {
        return torch::from_blob(data_ptr, shape, opts);
    };

    TensorMap global_weights;
    global_weights.emplace(W::embedding, make_weight({(long)model_config.vocab_size, (long)hidden_units}));
    global_weights.emplace(W::lm_head, make_weight({(long)model_config.vocab_size, (long)hidden_units}));

    TensorMaps layer_weights;
    for (int i = 0; i < model_config.num_layers; ++i) {
        TensorMap weights;
        weights.emplace(W::pre_ln_gamma, make_weight({(long)hidden_units}));
        weights.emplace(W::pre_ln_beta, make_weight({(long)hidden_units}));
        weights.emplace(W::attn_qkv_w, make_weight({(long)hidden_units, (long)(3 * hidden_units)}));
        weights.emplace(W::attn_qkv_b, make_weight({(long)(3 * hidden_units)}));
        weights.emplace(W::attn_ln_gamma, make_weight({(long)hidden_units}));
        weights.emplace(W::attn_ln_beta, make_weight({(long)hidden_units}));
        weights.emplace(W::attn_o_w, make_weight({(long)hidden_units, (long)hidden_units}));
        weights.emplace(W::attn_o_b, make_weight({(long)hidden_units, (long)hidden_units}));
        weights.emplace(W::post_ln_gamma, make_weight({(long)hidden_units}));
        weights.emplace(W::post_ln_beta, make_weight({(long)hidden_units}));
        weights.emplace(W::ffn_w3, make_weight({(long)hidden_units, (long)inter_size}));
        weights.emplace(W::ffn_b3, make_weight({(long)hidden_units, (long)inter_size}));
        weights.emplace(W::ffn_w2, make_weight({(long)inter_size, (long)hidden_units}));
        weights.emplace(W::ffn_b2, make_weight({(long)inter_size, (long)hidden_units}));
        weights.emplace(W::ffn_ln_gamma, make_weight({(long)inter_size}));
        weights.emplace(W::ffn_ln_beta, make_weight({(long)inter_size}));
        layer_weights.push_back(std::move(weights));
    }
    auto convert = rtp_llm::WeightsConverter(false);
    auto weights = convert.createGptWeights(std::make_unique<TensorMaps>(std::move(layer_weights)),
                                            std::make_unique<TensorMap>(std::move(global_weights)));

    // Create all config objects with defaults
    rtp_llm::MMModelConfig mm_model_config;
    model_config.mm_model_config = mm_model_config;
    rtp_llm::ParallelismConfig parallelism_config;
    model_config.output_vocab_ids    = config.output_vocab_ids;
    model_config.output_vocab_groups = config.output_vocab_groups;
    if (!config.output_vocab_ids.empty()) {
        // Both static and codebook pruning require the primary EOS in the compact vocabulary.
        model_config.special_tokens.eos_token_id = 0;
        model_config.output_vocab_padded_size    = static_cast<int64_t>(config.output_vocab_ids.size());
    }
    if (config.prefill_cp_enabled) {
        parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    }
    rtp_llm::PDSepConfig                 pd_sep_config;
    rtp_llm::ConcurrencyConfig           concurrency_config;
    rtp_llm::FMHAConfig                  fmha_config;
    rtp_llm::ProfilingDebugLoggingConfig profiling_debug_logging_config;
    profiling_debug_logging_config.enable_batch_record       = config.enable_batch_record;
    profiling_debug_logging_config.record_decode_sample_rate = config.record_decode_sample_rate;
    rtp_llm::HWKernelConfig             hw_kernel_config;
    rtp_llm::MoeConfig                  moe_config;
    rtp_llm::SpeculativeExecutionConfig sp_config;
    sp_config.type                   = config.speculative_enabled ? SP_TYPE_VANILLA : SP_TYPE_NONE;
    runtime_config.warm_up_with_loss = config.warm_up_with_loss;
    rtp_llm::CacheStoreConfig    cache_store_config;
    rtp_llm::MiscellaneousConfig misc_config;
    rtp_llm::ArpcConfig          arpc_config;
    rtp_llm::GrpcConfig          grpc_config;
    rtp_llm::VitConfig           vit_config;
    runtime_config.output_dispatcher_worker_count = config.output_dispatcher_worker_count;
    pd_sep_config.role_type                       = config.role_type;
    pd_sep_config.cache_store_rdma_mode           = false;
    runtime_config.worker_grpc_addrs              = {"127.0.0.1:12345"};

    rtp_llm::EngineInitParams rtp_llm_params(0,
                                             model_config,
                                             parallelism_config,
                                             runtime_config,
                                             pd_sep_config,
                                             concurrency_config,
                                             fmha_config,
                                             kv_cache_config,
                                             profiling_debug_logging_config,
                                             hw_kernel_config,
                                             moe_config,
                                             sp_config,
                                             cache_store_config,
                                             misc_config,
                                             arpc_config,
                                             grpc_config,
                                             vit_config,
                                             std::move(*weights));
    return rtp_llm_params;
}

std::shared_ptr<NormalEngine> createMockEngine(const CustomConfig& config) {
    rtp_llm::ModelConfig   model_config;
    rtp_llm::RuntimeConfig runtime_config;
    rtp_llm::KVCacheConfig kv_cache_config;
    EngineInitParams rtp_llm_params = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    // Set test model factory before engine construction so the model is available during startLoop()
    size_t vocab =
        model_config.output_vocab_ids.empty() ? model_config.vocab_size : model_config.output_vocab_ids.size();
    NormalExecutor::test_model_factory = [vocab, forward_shapes = config.forward_shapes](const GptModelInitParams&) {
        return std::make_unique<MockModel>(vocab, forward_shapes);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;
    return make_shared<NormalEngine>(rtp_llm_params, nullptr);
}

}  // namespace rtp_llm
