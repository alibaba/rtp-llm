#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/utils/KVCacheUtils.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace py = pybind11;

namespace rtp_llm {
void registerExecCtxOps(pybind11::module& m);
}

namespace rtp_llm::test {

struct PyWrappedModelTestPeer {
    static bool hasValidDecodeContinuation(const PyWrappedModel& model) {
        return model.decode_continuation_.valid;
    }

    static int decodeContinuationHeadroom(const PyWrappedModel& model) {
        return model.decode_continuation_.seq_len_headroom;
    }

    static bool isDynamicDecodeEnabled(const PyWrappedModel& model) {
        return model.dynamic_decode_enabled_;
    }
};

namespace {

constexpr size_t kPhysicalBlocks = 8;
constexpr size_t kTokensPerBlock = 8;
constexpr size_t kBlockStrideBytes = 64;

void ensureRuntimeInitialized(size_t device_id) {
    static std::once_flag runtime_once;
    std::call_once(runtime_once, [device_id]() {
        if (!isRuntimeInitialized()) {
            initRuntime(device_id);
        }
    });
}

struct TestCacheSpec: public KVCacheSpec {
    TestCacheSpec(std::string cache_tag, size_t tokens_per_block, size_t bytes):
        KVCacheSpec(
            std::move(cache_tag), static_cast<uint32_t>(tokens_per_block), static_cast<uint32_t>(tokens_per_block), 1),
        bytes_(bytes) {
        type = KVCacheSpecType::OpaqueState;
    }

    size_t block_size() const override {
        return bytes_;
    }
    size_t k_block_size() const override {
        return bytes_ / 2;
    }
    size_t v_block_size() const override {
        return bytes_ - k_block_size();
    }
    size_t block_size_bytes() const override {
        return bytes_;
    }
    size_t k_block_size_bytes() const override {
        return k_block_size();
    }
    size_t v_block_size_bytes() const override {
        return v_block_size();
    }
    DataType memoryLayoutDType() const override {
        return DataType::TYPE_INT8;
    }
    KVCacheSpecPtr clone() const override {
        return std::make_shared<TestCacheSpec>(*this);
    }
    std::string debugString(size_t = 0) const override {
        return "TestCacheSpec{" + tag + "}";
    }

private:
    size_t bytes_;
};

CacheConfig makeCacheConfig(bool use_hybrid_tags = false) {
    CacheConfig config;
    config.dtype                     = DataType::TYPE_INT8;
    config.layer_num                 = 1;
    config.seq_size_per_block        = kTokensPerBlock;
    config.use_opaque_kv_cache_store = true;

    GroupBase full_group;
    full_group.tag                       = "full";
    full_group.spec                      = std::make_shared<TestCacheSpec>("full", kTokensPerBlock, kBlockStrideBytes);
    full_group.policy                    = defaultCacheGroupPolicy(CacheGroupType::FULL);
    full_group.policy.explicit_block_num = kPhysicalBlocks;
    full_group.block_num                 = kPhysicalBlocks;

    LayerBase layer;
    layer.layer_id = 0;
    if (use_hybrid_tags) {
        GroupBase lin_group;
        lin_group.tag  = "linear";
        lin_group.spec = std::make_shared<TestCacheSpec>("linear", kTokensPerBlock, kBlockStrideBytes);
        lin_group.policy                    = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
        lin_group.policy.explicit_block_num = kPhysicalBlocks;
        lin_group.block_num                 = kPhysicalBlocks;
        layer.group_tags                    = {"linear", "full"};
        config.setTopology({std::move(lin_group), std::move(full_group)}, {std::move(layer)});
    } else {
        layer.group_tags = {"full"};
        config.setTopology({std::move(full_group)}, {std::move(layer)});
    }
    return config;
}

GroupedCacheLayerLayout makeLayout(const CacheConfig& config) {
    GroupedCacheLayerLayout::GroupLayouts layouts;
    for (const auto& group : config.topology().groups()) {
        auto storage =
            torch::zeros({static_cast<int64_t>(kPhysicalBlocks), static_cast<int64_t>(group.kvBlockStrideBytes())},
                         torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        layouts.emplace(group.tag,
                        CacheLayerLayout(std::vector<BlockBufferPtrInfo>{{std::move(storage), torch::Tensor()}}));
    }
    return GroupedCacheLayerLayout(config.topologyPtr(), std::move(layouts));
}

class PyWrappedModelHarness {
public:
    PyWrappedModelHarness(py::object                          py_model,
                          const torch::Tensor&                lm_head_kernel,
                          const std::optional<torch::Tensor>& lm_head_scales,
                          int64_t                             hidden_size,
                          size_t                              model_id,
                          bool                                is_prefill_cuda_graph,
                          bool                                enable_cuda_graph,
                          bool                                is_sparse,
                          int                                 sp_gen_num_per_cycle,
                          bool                                emit_bf16_logits,
                          std::vector<int>                    decode_capture_batch_sizes,
                          bool                                check_nan,
                          int                                 position_id_len_factor,
                          std::vector<int>                    decode_capture_seq_len_buckets,
                          std::string                         dynamic_k_schedule,
                          std::vector<int>                    prefill_capture_seq_lens,
                          bool                                use_hybrid_tags,
                          size_t                              tp_size,
                          size_t                              tp_rank,
                          size_t                              vocab_size,
                          size_t                              output_vocab_size,
                          size_t                              output_vocab_padded_size,
                          bool                                lm_head_replicated,
                          bool                                enable_distributed_argmax) {
        ensureRuntimeInitialized(tp_rank);

        ParallelismConfig parallelism_config;
        parallelism_config.tp_size          = static_cast<int64_t>(tp_size);
        parallelism_config.tp_rank          = static_cast<int64_t>(tp_rank);
        parallelism_config.world_size       = static_cast<int64_t>(tp_size);
        parallelism_config.world_rank       = static_cast<int64_t>(tp_rank);
        parallelism_config.local_world_size = static_cast<int64_t>(tp_size);

        const auto cache_config = makeCacheConfig(use_hybrid_tags);
        auto       manager      = std::make_shared<KVCacheManager>(cache_config,
                                                                   /*warmup=*/true,
                                                                   /*metrics_reporter=*/nullptr,
                                                                   KVCacheConfig{},
                                                                   parallelism_config);
        RTP_LLM_CHECK_WITH_INFO(manager->init(), "test KVCacheManager init failed");
        auto layout = makeLayout(cache_config);

        Weights weights;
        weights.layers.resize(1);
        if (lm_head_kernel.defined() && lm_head_kernel.numel() > 0) {
            auto lm_head    = std::make_shared<DenseWeights>();
            lm_head->kernel = lm_head_kernel;
            if (lm_head_scales.has_value() && lm_head_scales->defined()) {
                lm_head->scales = *lm_head_scales;
            }
            weights.lm_head = std::move(lm_head);
        }

        GptModelDescription description;
        description.data_type                    = DataType::TYPE_BF16;
        description.norm_type                    = NormType::rmsnorm;
        description.attention_conf.head_num      = tp_size > 1 ? tp_size : size_t{1};
        description.attention_conf.kv_head_num   = tp_size > 1 ? tp_size : size_t{1};
        description.attention_conf.size_per_head = static_cast<size_t>(hidden_size);
        description.attention_conf.is_sparse     = is_sparse;
        description.vocab_size                   = vocab_size;
        description.output_vocab_size            = output_vocab_size;
        description.output_vocab_padded_size     = output_vocab_padded_size;
        description.lm_head_replicated           = lm_head_replicated;
        if (position_id_len_factor > 0) {
            description.attention_conf.rope_config.style        = RopeStyle::Mrope;
            description.attention_conf.rope_config.index_factor = position_id_len_factor;
        }

        HWKernelConfig hw_kernel_config;
        hw_kernel_config.enable_cuda_graph              = enable_cuda_graph;
        hw_kernel_config.decode_capture_batch_sizes     = std::move(decode_capture_batch_sizes);
        hw_kernel_config.decode_capture_seq_len_buckets = std::move(decode_capture_seq_len_buckets);
        hw_kernel_config.prefill_capture_seq_lens       = std::move(prefill_capture_seq_lens);

        SpeculativeExecutionConfig sp_config;
        if (sp_gen_num_per_cycle > 0 || !dynamic_k_schedule.empty()) {
            sp_config.type               = SP_TYPE_MTP;
            sp_config.gen_num_per_cycle  = sp_gen_num_per_cycle > 0 ? sp_gen_num_per_cycle : 1;
            sp_config.dynamic_k_schedule = std::move(dynamic_k_schedule);
        } else {
            sp_config.type = SP_TYPE_NONE;
        }

        ConcurrencyConfig concurrency_config;
        concurrency_config.concurrency_limit = 4;

        RuntimeConfig runtime_config;
        runtime_config.max_generate_batch_size = 4;

        ProfilingDebugLoggingConfig debug_config;
        debug_config.check_nan = check_nan;

        GptModelInitParams params{std::move(weights),
                                  std::move(description),
                                  std::move(layout),
                                  model_id,
                                  parallelism_config,
                                  std::move(hw_kernel_config),
                                  std::move(debug_config),
                                  std::move(runtime_config),
                                  std::move(concurrency_config),
                                  std::move(sp_config),
                                  /*max_seq_len=*/64,
                                  hidden_size,
                                  std::move(manager),
                                  /*mtp_cache_config_index=*/std::nullopt};
        params.kernel_block_table_width  = 2;
        params.emit_bf16_logits          = emit_bf16_logits;
        params.enable_distributed_argmax = enable_distributed_argmax;

        model_ = std::make_unique<PyWrappedModel>(
            params,
            std::move(py_model),
            is_prefill_cuda_graph,
            /*use_spec_decoding=*/model_id == 0 && params.sp_config.type != SP_TYPE_NONE);
    }

    void updateKVCacheKernelBlockId(const torch::Tensor&                combo_tokens,
                                    const torch::Tensor&                input_lengths,
                                    const torch::Tensor&                prefix_lengths,
                                    const torch::Tensor&                sequence_lengths,
                                    const torch::Tensor&                kv_cache_kernel_block_id,
                                    const std::optional<torch::Tensor>& lm_output_indexes,
                                    bool                                is_target_verify,
                                    bool                                is_draft_extend) {
        GptModelInputs inputs = makeModelInputs(combo_tokens,
                                                input_lengths,
                                                prefix_lengths,
                                                sequence_lengths,
                                                kv_cache_kernel_block_id,
                                                lm_output_indexes,
                                                torch::Tensor(),
                                                torch::Tensor(),
                                                is_target_verify,
                                                is_draft_extend,
                                                false,
                                                false,
                                                false);
        model_->updateKVCacheKernelBlockId(inputs);
    }

    void releaseBuffers() {
        model_->releaseBuffers();
    }

    bool hasValidDecodeContinuation() const {
        return PyWrappedModelTestPeer::hasValidDecodeContinuation(*model_);
    }

    int decodeContinuationHeadroom() const {
        return PyWrappedModelTestPeer::decodeContinuationHeadroom(*model_);
    }

    bool isDynamicDecodeEnabled() const {
        return PyWrappedModelTestPeer::isDynamicDecodeEnabled(*model_);
    }

    bool supportsDirectTargetVerifyReplay(size_t batch_size, size_t tokens_per_bs) const {
        return model_->supportsDirectTargetVerifyReplay(batch_size, tokens_per_bs);
    }

    bool supportsDirectDraftPrefillReplay(size_t batch_size, size_t tokens_per_bs) const {
        return model_->supportsDirectDraftPrefillReplay(batch_size, tokens_per_bs);
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t num_tokens) {
        return model_->getMtpTargetHiddenStates(num_tokens);
    }

    torch::Tensor getMtpLastHiddenStates(int64_t num_tokens) {
        return model_->getMtpLastHiddenStates(num_tokens);
    }

    void prepareAttentionInputs(const torch::Tensor&                combo_tokens,
                                const torch::Tensor&                input_lengths,
                                const torch::Tensor&                prefix_lengths,
                                const torch::Tensor&                sequence_lengths,
                                const torch::Tensor&                kv_cache_kernel_block_id,
                                const std::optional<torch::Tensor>& lm_output_indexes,
                                bool                                is_target_verify,
                                bool                                is_draft_extend,
                                bool                                skip_forward_event_sync,
                                const std::optional<torch::Tensor>& combo_position_ids,
                                const std::vector<std::string>&     kv_cache_group_tags) {
        GptModelInputs inputs = makeModelInputs(combo_tokens,
                                                input_lengths,
                                                prefix_lengths,
                                                sequence_lengths,
                                                kv_cache_kernel_block_id,
                                                lm_output_indexes,
                                                torch::Tensor(),
                                                combo_position_ids.value_or(torch::Tensor()),
                                                is_target_verify,
                                                is_draft_extend,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                torch::Tensor(),
                                                torch::Tensor(),
                                                kv_cache_group_tags);
        model_->prepareAttentionInputs(inputs, skip_forward_event_sync);
    }

    py::dict forward(const torch::Tensor&                combo_tokens,
                     const torch::Tensor&                input_lengths,
                     const torch::Tensor&                prefix_lengths,
                     const torch::Tensor&                sequence_lengths,
                     const torch::Tensor&                kv_cache_kernel_block_id,
                     const std::optional<torch::Tensor>& lm_output_indexes,
                     const std::optional<torch::Tensor>& last_hidden_states,
                     const std::optional<torch::Tensor>& combo_position_ids,
                     bool                                is_target_verify,
                     bool                                is_draft_extend,
                     bool                                skip_lm_head,
                     bool                                need_all_logits,
                     bool                                need_all_hidden_states,
                     bool                                release_buffers,
                     bool                                allow_borrowed_graph_logits,
                     bool                                warmup,
                     bool                                is_fake_stream,
                     bool                                pd_separation,
                     const std::optional<torch::Tensor>& text_tokens_mask,
                     const std::optional<torch::Tensor>& sequence_lengths_plus_1,
                     const std::vector<std::string>&     kv_cache_group_tags,
                     bool                                prefer_distributed_argmax) {
        GptModelInputs inputs  = makeModelInputs(combo_tokens,
                                                input_lengths,
                                                prefix_lengths,
                                                sequence_lengths,
                                                kv_cache_kernel_block_id,
                                                lm_output_indexes,
                                                last_hidden_states.value_or(torch::Tensor()),
                                                combo_position_ids.value_or(torch::Tensor()),
                                                is_target_verify,
                                                is_draft_extend,
                                                skip_lm_head,
                                                need_all_logits,
                                                need_all_hidden_states,
                                                allow_borrowed_graph_logits,
                                                warmup,
                                                is_fake_stream,
                                                pd_separation,
                                                text_tokens_mask.value_or(torch::Tensor()),
                                                sequence_lengths_plus_1.value_or(torch::Tensor()),
                                                kv_cache_group_tags,
                                                prefer_distributed_argmax);
        auto outputs = model_->forward(inputs);
        if (release_buffers) {
            model_->releaseBuffers();
        }
        py::dict result;
        result["logits"]            = outputs.logits;
        result["hidden_states"]     = outputs.hidden_states;
        result["all_hidden_states"] = outputs.all_hidden_states;
        result["token_ids"]         = outputs.token_ids.defined() ? py::cast(outputs.token_ids) : py::none();
        return result;
    }

    void initMultiStepDraftDecodeGraphs(const std::vector<int>& k_steps_list, const torch::Tensor& d2t_map) {
        auto d2t_copy = d2t_map;
        CudaGraphRunner::MultiStepSampleFn sample_fn =
            [d2t_copy](const at::Tensor& logits, int bs) -> at::Tensor {
            auto tok = logits.argmax(-1).to(torch::kInt32);
            if (d2t_copy.defined() && d2t_copy.numel() > 0) {
                execMappingDraft2Target({tok, d2t_copy, static_cast<size_t>(bs), 0, 1});
            }
            return tok;
        };
        model_->initMultiStepDraftDecodeGraphs(k_steps_list, d2t_map, std::move(sample_fn));
    }

    bool supportsDirectMultiStepDraftDecode(int batch_size, int k_steps) const {
        return model_->supportsDirectMultiStepDraftDecode(batch_size, k_steps);
    }

    std::optional<torch::Tensor> tryForwardMultiStepDraftDecode(const torch::Tensor&                combo_tokens,
                                                                const torch::Tensor&                input_lengths,
                                                                const torch::Tensor&                prefix_lengths,
                                                                const torch::Tensor&                sequence_lengths,
                                                                const torch::Tensor&                kv_cache_kernel_block_id,
                                                                const std::optional<torch::Tensor>& last_hidden_states,
                                                                int                                 k_steps) {
        GptModelInputs inputs = makeModelInputs(combo_tokens,
                                                input_lengths,
                                                prefix_lengths,
                                                sequence_lengths,
                                                kv_cache_kernel_block_id,
                                                std::nullopt,
                                                last_hidden_states.value_or(torch::Tensor()),
                                                torch::Tensor(),
                                                /*is_target_verify=*/false,
                                                /*is_draft_extend=*/false,
                                                /*skip_lm_head=*/false,
                                                /*need_all_logits=*/false,
                                                /*need_all_hidden_states=*/false);
        torch::Tensor  out_tokens;
        if (!model_->tryForwardMultiStepDraftDecode(inputs, k_steps, out_tokens)) {
            return std::nullopt;
        }
        return out_tokens;
    }

    py::dict forwardDecodeContinuation(const torch::Tensor&                combo_tokens,
                                       const torch::Tensor&                input_lengths,
                                       const torch::Tensor&                prefix_lengths,
                                       const torch::Tensor&                sequence_lengths,
                                       const torch::Tensor&                kv_cache_kernel_block_id,
                                       const std::optional<torch::Tensor>& lm_output_indexes,
                                       const std::optional<torch::Tensor>& last_hidden_states,
                                       const std::optional<torch::Tensor>& combo_position_ids,
                                       bool                                is_target_verify,
                                       bool                                is_draft_extend,
                                       bool                                skip_lm_head,
                                       bool                                need_all_logits,
                                       bool                                need_all_hidden_states,
                                       bool                                release_buffers,
                                       bool                                allow_borrowed_graph_logits) {
        GptModelInputs inputs = makeModelInputs(combo_tokens,
                                                input_lengths,
                                                prefix_lengths,
                                                sequence_lengths,
                                                kv_cache_kernel_block_id,
                                                lm_output_indexes,
                                                last_hidden_states.value_or(torch::Tensor()),
                                                combo_position_ids.value_or(torch::Tensor()),
                                                is_target_verify,
                                                is_draft_extend,
                                                skip_lm_head,
                                                need_all_logits,
                                                need_all_hidden_states,
                                                allow_borrowed_graph_logits);
        auto outputs = model_->forwardDecodeContinuation(inputs);
        if (release_buffers) {
            model_->releaseBuffers();
        }
        py::dict result;
        result["logits"]            = outputs.logits;
        result["hidden_states"]     = outputs.hidden_states;
        result["all_hidden_states"] = outputs.all_hidden_states;
        return result;
    }

private:
    static GptModelInputs makeModelInputs(const torch::Tensor&                combo_tokens,
                                          const torch::Tensor&                input_lengths,
                                          const torch::Tensor&                prefix_lengths,
                                          const torch::Tensor&                sequence_lengths,
                                          const torch::Tensor&                kv_cache_kernel_block_id,
                                          const std::optional<torch::Tensor>& lm_output_indexes,
                                          const torch::Tensor&                last_hidden_states,
                                          const torch::Tensor&                combo_position_ids,
                                          bool                                is_target_verify,
                                          bool                                is_draft_extend,
                                          bool                                skip_lm_head,
                                          bool                                need_all_logits,
                                          bool                                need_all_hidden_states,
                                          bool                                allow_borrowed_graph_logits = false,
                                          bool                                warmup                      = false,
                                          bool                                is_fake_stream              = false,
                                          bool                                pd_separation               = false,
                                          const torch::Tensor&                text_tokens_mask    = torch::Tensor(),
                                          const torch::Tensor&                seq_lengths_plus_1  = torch::Tensor(),
                                          const std::vector<std::string>&     kv_cache_group_tags = {},
                                          bool                                prefer_distributed_argmax = false) {
        GptModelInputs inputs;
        inputs.combo_tokens             = combo_tokens;
        inputs.input_lengths            = input_lengths;
        inputs.prefix_lengths           = prefix_lengths;
        inputs.sequence_lengths         = sequence_lengths;
        inputs.kv_cache_kernel_block_id = kv_cache_kernel_block_id;
        inputs.kv_cache_block_id        = kv_cache_kernel_block_id;
        if (lm_output_indexes.has_value() && lm_output_indexes->defined()) {
            inputs.lm_output_indexes = *lm_output_indexes;
        }
        if (last_hidden_states.defined() && last_hidden_states.numel() > 0) {
            inputs.last_hidden_states = last_hidden_states;
        }
        if (combo_position_ids.defined() && combo_position_ids.numel() > 0) {
            inputs.combo_position_ids = combo_position_ids;
        }
        if (text_tokens_mask.defined() && text_tokens_mask.numel() > 0) {
            inputs.text_tokens_mask = text_tokens_mask;
        }
        if (seq_lengths_plus_1.defined() && seq_lengths_plus_1.numel() > 0) {
            inputs.sequence_lengths_plus_1 = seq_lengths_plus_1;
        }
        inputs.kv_cache_group_tags         = kv_cache_group_tags;
        inputs.prefer_distributed_argmax   = prefer_distributed_argmax;
        inputs.is_target_verify            = is_target_verify;
        inputs.is_draft_extend             = is_draft_extend;
        inputs.skip_lm_head                = skip_lm_head;
        inputs.need_all_logits             = need_all_logits;
        inputs.need_all_hidden_states      = need_all_hidden_states;
        inputs.allow_borrowed_graph_logits = allow_borrowed_graph_logits;
        inputs.warmup                      = warmup;
        inputs.is_fake_stream              = is_fake_stream;
        inputs.pd_separation               = pd_separation;
        return inputs;
    }

    std::unique_ptr<PyWrappedModel> model_;
};

}  // namespace
}  // namespace rtp_llm::test

PYBIND11_MODULE(libth_pywrapped_in_graph_lm_head_test, m) {
    torch_ext::registerPyOpDefs(m);
    rtp_llm::registerExecCtxOps(m);
    py::class_<rtp_llm::test::PyWrappedModelHarness>(m, "PyWrappedModelHarness")
        .def(py::init<py::object,
                      const torch::Tensor&,
                      const std::optional<torch::Tensor>&,
                      int64_t,
                      size_t,
                      bool,
                      bool,
                      bool,
                      int,
                      bool,
                      std::vector<int>,
                      bool,
                      int,
                      std::vector<int>,
                      std::string,
                      std::vector<int>,
                      bool,
                      size_t,
                      size_t,
                      size_t,
                      size_t,
                      size_t,
                      bool,
                      bool>(),
             py::arg("py_model"),
             py::arg("lm_head_kernel"),
             py::arg("lm_head_scales")                 = std::nullopt,
             py::arg("hidden_size")                    = 16,
             py::arg("model_id")                       = 0,
             py::arg("is_prefill_cuda_graph")          = false,
             py::arg("enable_cuda_graph")              = true,
             py::arg("is_sparse")                      = false,
             py::arg("sp_gen_num_per_cycle")           = 0,
             py::arg("emit_bf16_logits")               = false,
             py::arg("decode_capture_batch_sizes")     = std::vector<int>{1, 2, 4},
             py::arg("check_nan")                      = false,
             py::arg("position_id_len_factor")         = 0,
             py::arg("decode_capture_seq_len_buckets") = std::vector<int>{},
             py::arg("dynamic_k_schedule")             = std::string{},
             py::arg("prefill_capture_seq_lens")       = std::vector<int>{},
             py::arg("use_hybrid_tags")                = false,
             py::arg("tp_size")                        = 1,
             py::arg("tp_rank")                        = 0,
             py::arg("vocab_size")                     = 0,
             py::arg("output_vocab_size")              = 0,
             py::arg("output_vocab_padded_size")       = 0,
             py::arg("lm_head_replicated")             = false,
             py::arg("enable_distributed_argmax")      = true)
        .def("release_buffers", &rtp_llm::test::PyWrappedModelHarness::releaseBuffers)
        .def("has_valid_decode_continuation", &rtp_llm::test::PyWrappedModelHarness::hasValidDecodeContinuation)
        .def("decode_continuation_headroom", &rtp_llm::test::PyWrappedModelHarness::decodeContinuationHeadroom)
        .def("is_dynamic_decode_enabled", &rtp_llm::test::PyWrappedModelHarness::isDynamicDecodeEnabled)
        .def("supports_direct_target_verify_replay",
             &rtp_llm::test::PyWrappedModelHarness::supportsDirectTargetVerifyReplay,
             py::arg("batch_size"),
             py::arg("tokens_per_bs"))
        .def("supports_direct_draft_prefill_replay",
             &rtp_llm::test::PyWrappedModelHarness::supportsDirectDraftPrefillReplay,
             py::arg("batch_size"),
             py::arg("tokens_per_bs"))
        .def("get_mtp_target_hidden_states",
             &rtp_llm::test::PyWrappedModelHarness::getMtpTargetHiddenStates,
             py::arg("num_tokens"))
        .def("get_mtp_last_hidden_states",
             &rtp_llm::test::PyWrappedModelHarness::getMtpLastHiddenStates,
             py::arg("num_tokens"))
        .def("update_kv_cache_kernel_block_id",
             &rtp_llm::test::PyWrappedModelHarness::updateKVCacheKernelBlockId,
             py::arg("combo_tokens"),
             py::arg("input_lengths"),
             py::arg("prefix_lengths"),
             py::arg("sequence_lengths"),
             py::arg("kv_cache_kernel_block_id"),
             py::arg("lm_output_indexes") = std::nullopt,
             py::arg("is_target_verify")  = false,
             py::arg("is_draft_extend")   = false)
        .def("prepare_attention_inputs",
             &rtp_llm::test::PyWrappedModelHarness::prepareAttentionInputs,
             py::arg("combo_tokens"),
             py::arg("input_lengths"),
             py::arg("prefix_lengths"),
             py::arg("sequence_lengths"),
             py::arg("kv_cache_kernel_block_id"),
             py::arg("lm_output_indexes")       = std::nullopt,
             py::arg("is_target_verify")        = false,
             py::arg("is_draft_extend")         = false,
             py::arg("skip_forward_event_sync") = false,
             py::arg("combo_position_ids")      = std::nullopt,
             py::arg("kv_cache_group_tags")     = std::vector<std::string>{})
        .def("forward",
             &rtp_llm::test::PyWrappedModelHarness::forward,
             py::arg("combo_tokens"),
             py::arg("input_lengths"),
             py::arg("prefix_lengths"),
             py::arg("sequence_lengths"),
             py::arg("kv_cache_kernel_block_id"),
             py::arg("lm_output_indexes")           = std::nullopt,
             py::arg("last_hidden_states")          = std::nullopt,
             py::arg("combo_position_ids")          = std::nullopt,
             py::arg("is_target_verify")            = false,
             py::arg("is_draft_extend")             = false,
             py::arg("skip_lm_head")                = false,
             py::arg("need_all_logits")             = false,
             py::arg("need_all_hidden_states")      = false,
             py::arg("release_buffers")             = true,
             py::arg("allow_borrowed_graph_logits") = false,
             py::arg("warmup")                      = false,
             py::arg("is_fake_stream")              = false,
             py::arg("pd_separation")               = false,
             py::arg("text_tokens_mask")            = std::nullopt,
             py::arg("sequence_lengths_plus_1")     = std::nullopt,
             py::arg("kv_cache_group_tags")         = std::vector<std::string>{},
             py::arg("prefer_distributed_argmax")   = false)
        .def("forward_decode_continuation",
             &rtp_llm::test::PyWrappedModelHarness::forwardDecodeContinuation,
             py::arg("combo_tokens"),
             py::arg("input_lengths"),
             py::arg("prefix_lengths"),
             py::arg("sequence_lengths"),
             py::arg("kv_cache_kernel_block_id"),
             py::arg("lm_output_indexes")           = std::nullopt,
             py::arg("last_hidden_states")          = std::nullopt,
             py::arg("combo_position_ids")          = std::nullopt,
             py::arg("is_target_verify")            = false,
             py::arg("is_draft_extend")             = false,
             py::arg("skip_lm_head")                = false,
             py::arg("need_all_logits")             = false,
             py::arg("need_all_hidden_states")      = false,
             py::arg("release_buffers")             = false,
             py::arg("allow_borrowed_graph_logits") = false)
        .def("init_multi_step_draft_decode_graphs",
             &rtp_llm::test::PyWrappedModelHarness::initMultiStepDraftDecodeGraphs,
             py::arg("k_steps_list"),
             py::arg("d2t_map") = torch::Tensor())
        .def("supports_direct_multi_step_draft_decode",
             &rtp_llm::test::PyWrappedModelHarness::supportsDirectMultiStepDraftDecode,
             py::arg("batch_size"),
             py::arg("k_steps"))
        .def("try_forward_multi_step_draft_decode",
             &rtp_llm::test::PyWrappedModelHarness::tryForwardMultiStepDraftDecode,
             py::arg("combo_tokens"),
             py::arg("input_lengths"),
             py::arg("prefix_lengths"),
             py::arg("sequence_lengths"),
             py::arg("kv_cache_kernel_block_id"),
             py::arg("last_hidden_states") = std::nullopt,
             py::arg("k_steps")            = 1);
}
