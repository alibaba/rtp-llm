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
    static bool hasValidDecodeContinuation(const PyWrappedModel& m) { return m.graph_runner_ != nullptr && m.graph_runner_->hasValidDecodeContinuation(); }
    static bool isDynamicDecodeEnabled(const PyWrappedModel& m) { return m.dynamic_decode_enabled_; }
};
namespace {
constexpr size_t kPhysicalBlocks = 8, kTokensPerBlock = 8, kBlockStrideBytes = 64;
void ensureRuntimeInitialized(size_t device_id) {
    static std::once_flag once;
    std::call_once(once, [device_id]() { if (!isRuntimeInitialized()) initRuntime(device_id); });
}
struct TestCacheSpec: public KVCacheSpec {
    TestCacheSpec(std::string t, size_t tpb, size_t b): KVCacheSpec(std::move(t), uint32_t(tpb), uint32_t(tpb), 1), bytes_(b) { type = KVCacheSpecType::OpaqueState; }
    size_t         block_size() const override { return bytes_; }
    size_t         k_block_size() const override { return bytes_ / 2; }
    size_t         v_block_size() const override { return bytes_ - k_block_size(); }
    size_t         block_size_bytes() const override { return bytes_; }
    size_t         k_block_size_bytes() const override { return k_block_size(); }
    size_t         v_block_size_bytes() const override { return v_block_size(); }
    DataType       memoryLayoutDType() const override { return DataType::TYPE_INT8; }
    KVCacheSpecPtr clone() const override { return std::make_shared<TestCacheSpec>(*this); }
    std::string    debugString(size_t = 0) const override { return "TestCacheSpec{" + tag + "}"; }
    size_t bytes_;
};
CacheConfig makeCacheConfig() {
    CacheConfig c; c.dtype = DataType::TYPE_INT8; c.layer_num = 1; c.seq_size_per_block = kTokensPerBlock; c.use_opaque_kv_cache_store = true;
    GroupBase g; g.tag = "full"; g.spec = std::make_shared<TestCacheSpec>("full", kTokensPerBlock, kBlockStrideBytes);
    g.policy = defaultCacheGroupPolicy(CacheGroupType::FULL); g.policy.explicit_block_num = kPhysicalBlocks; g.block_num = kPhysicalBlocks;
    LayerBase l; l.layer_id = 0; l.group_tags = {"full"}; c.setTopology({std::move(g)}, {std::move(l)}); return c;
}
GroupedCacheLayerLayout makeLayout(const CacheConfig& c) {
    GroupedCacheLayerLayout::GroupLayouts layouts;
    for (const auto& g : c.topology().groups()) {
        auto st = torch::zeros({int64_t(kPhysicalBlocks), int64_t(g.kvBlockStrideBytes())}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        layouts.emplace(g.tag, CacheLayerLayout(std::vector<BlockBufferPtrInfo>{{std::move(st), torch::Tensor()}}));
    }
    return GroupedCacheLayerLayout(c.topologyPtr(), std::move(layouts));
}
class PyWrappedModelHarness {
public:
    PyWrappedModelHarness(py::object py_model, const torch::Tensor& lm_head_kernel, int64_t hidden_size, size_t model_id,
                          bool enable_cuda_graph, int sp_gen_num_per_cycle, std::vector<int> decode_capture_batch_sizes, int position_id_len_factor) {
        ensureRuntimeInitialized(0);
        ParallelismConfig pc; pc.tp_size = 1; pc.world_size = 1; pc.local_world_size = 1;
        const auto cc_cfg = makeCacheConfig();
        auto mgr = std::make_shared<KVCacheManager>(cc_cfg, true, nullptr, KVCacheConfig{}, pc);
        RTP_LLM_CHECK_WITH_INFO(mgr->init(), "test KVCacheManager init failed");
        Weights w; w.layers.resize(1);
        if (lm_head_kernel.defined() && lm_head_kernel.numel() > 0) {
            auto lm = std::make_shared<DenseWeights>(); lm->kernel = lm_head_kernel; w.lm_head = std::move(lm);
        }
        GptModelDescription desc; desc.data_type = DataType::TYPE_BF16; desc.norm_type = NormType::rmsnorm;
        desc.attention_conf.head_num = 1; desc.attention_conf.kv_head_num = 1; desc.attention_conf.size_per_head = size_t(hidden_size);
        if (position_id_len_factor > 0) {
            desc.attention_conf.rope_config.style = RopeStyle::Mrope; desc.attention_conf.rope_config.index_factor = position_id_len_factor;
        }
        HWKernelConfig hw; hw.enable_cuda_graph = enable_cuda_graph; hw.decode_capture_batch_sizes = std::move(decode_capture_batch_sizes);
        SpeculativeExecutionConfig sp; sp.type = sp_gen_num_per_cycle > 0 ? SP_TYPE_MTP : SP_TYPE_NONE; sp.gen_num_per_cycle = sp_gen_num_per_cycle;
        ConcurrencyConfig cc; cc.concurrency_limit = 4; RuntimeConfig rc; rc.max_generate_batch_size = 4;
        GptModelInitParams params{std::move(w), std::move(desc), makeLayout(cc_cfg), model_id, pc, std::move(hw),
                                  ProfilingDebugLoggingConfig{}, std::move(rc), std::move(cc), std::move(sp), 64, hidden_size, std::move(mgr), std::nullopt};
        params.kernel_block_table_width = 2;
        model_ = std::make_unique<PyWrappedModel>(params, std::move(py_model), false, model_id == 0 && params.sp_config.type != SP_TYPE_NONE);
    }
    void releaseBuffers() { model_->releaseBuffers(); }
    bool hasValidDecodeContinuation() const { return PyWrappedModelTestPeer::hasValidDecodeContinuation(*model_); }
    bool isDynamicDecodeEnabled() const { return PyWrappedModelTestPeer::isDynamicDecodeEnabled(*model_); }
    py::dict forward(const torch::Tensor& combo_tokens, const torch::Tensor& input_lengths, const torch::Tensor& prefix_lengths,
                     const torch::Tensor& sequence_lengths, const torch::Tensor& kv_cache_kernel_block_id,
                     const std::optional<torch::Tensor>& lm_output_indexes, const std::optional<torch::Tensor>& last_hidden_states,
                     const std::optional<torch::Tensor>& combo_position_ids, bool is_target_verify, bool skip_lm_head,
                     bool need_all_logits, bool need_all_hidden_states, bool release_buffers, bool allow_borrowed_graph_outputs,
                     bool warmup, bool is_fake_stream, bool pd_separation, const std::optional<torch::Tensor>& text_tokens_mask,
                     const std::vector<std::string>& kv_cache_group_tags, bool allow_decode_continuation) {
        GptModelInputs in;
        in.combo_tokens = combo_tokens; in.input_lengths = input_lengths; in.prefix_lengths = prefix_lengths;
        in.sequence_lengths = sequence_lengths; in.kv_cache_kernel_block_id = kv_cache_kernel_block_id; in.kv_cache_block_id = kv_cache_kernel_block_id;
        if (lm_output_indexes && lm_output_indexes->defined()) in.lm_output_indexes = *lm_output_indexes;
        if (last_hidden_states && last_hidden_states->defined() && last_hidden_states->numel() > 0) in.last_hidden_states = *last_hidden_states;
        if (combo_position_ids && combo_position_ids->defined() && combo_position_ids->numel() > 0) in.combo_position_ids = *combo_position_ids;
        if (text_tokens_mask && text_tokens_mask->defined() && text_tokens_mask->numel() > 0) in.text_tokens_mask = *text_tokens_mask;
        in.kv_cache_group_tags = kv_cache_group_tags; in.is_target_verify = is_target_verify; in.skip_lm_head = skip_lm_head;
        in.need_all_logits = need_all_logits; in.need_all_hidden_states = need_all_hidden_states;
        in.allow_borrowed_graph_outputs = allow_borrowed_graph_outputs; in.allow_decode_continuation = allow_decode_continuation;
        in.warmup = warmup; in.is_fake_stream = is_fake_stream; in.pd_separation = pd_separation;
        auto out = model_->forward(in);
        if (release_buffers) model_->releaseBuffers();
        py::dict res; res["logits"] = out.logits; res["hidden_states"] = out.hidden_states; res["all_hidden_states"] = out.all_hidden_states; return res;
    }
    std::unique_ptr<PyWrappedModel> model_;
};
}  // namespace
}  // namespace rtp_llm::test
PYBIND11_MODULE(libth_pywrapped_in_graph_lm_head_test, m) {
    rtp_llm::registerExecCtxOps(m);
    py::class_<rtp_llm::test::PyWrappedModelHarness>(m, "PyWrappedModelHarness")
        .def(py::init<py::object, const torch::Tensor&, int64_t, size_t, bool, int, std::vector<int>, int>(),
             py::arg("py_model"), py::arg("lm_head_kernel"), py::arg("hidden_size") = 16, py::arg("model_id") = 0,
             py::arg("enable_cuda_graph") = true, py::arg("sp_gen_num_per_cycle") = 0,
             py::arg("decode_capture_batch_sizes") = std::vector<int>{1, 2, 4}, py::arg("position_id_len_factor") = 0)
        .def("release_buffers", &rtp_llm::test::PyWrappedModelHarness::releaseBuffers)
        .def("has_valid_decode_continuation", &rtp_llm::test::PyWrappedModelHarness::hasValidDecodeContinuation)
        .def("is_dynamic_decode_enabled", &rtp_llm::test::PyWrappedModelHarness::isDynamicDecodeEnabled)
        .def("forward", &rtp_llm::test::PyWrappedModelHarness::forward,
             py::arg("combo_tokens"), py::arg("input_lengths"), py::arg("prefix_lengths"), py::arg("sequence_lengths"),
             py::arg("kv_cache_kernel_block_id"), py::arg("lm_output_indexes") = std::nullopt,
             py::arg("last_hidden_states") = std::nullopt, py::arg("combo_position_ids") = std::nullopt,
             py::arg("is_target_verify") = false, py::arg("skip_lm_head") = false, py::arg("need_all_logits") = false,
             py::arg("need_all_hidden_states") = false, py::arg("release_buffers") = true,
             py::arg("allow_borrowed_graph_outputs") = false, py::arg("warmup") = false, py::arg("is_fake_stream") = false,
             py::arg("pd_separation") = false, py::arg("text_tokens_mask") = std::nullopt,
             py::arg("kv_cache_group_tags") = std::vector<std::string>{}, py::arg("allow_decode_continuation") = false);
}
