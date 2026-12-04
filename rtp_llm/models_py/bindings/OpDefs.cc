#include "OpDefs.h"
#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"

namespace torch_ext {

size_t KVCache::getEntriesPerBlock(const std::string& tag) const {
    const auto& group = grouped_layout_.topology().group(tag);
    const auto* spec  = dynamic_cast<const rtp_llm::OpaqueKVCacheSpec*>(group.spec.get());
    if (!spec) {
        return 0;
    }
    size_t entries = spec->entriesPerBlock();
    if (group.policy.group_type == rtp_llm::CacheGroupType::FULL && spec->type == rtp_llm::KVCacheSpecType::OpaqueKV) {
        const auto pages = group.kernelBlocksPerKvBlock();
        RTP_LLM_CHECK_WITH_INFO(
            pages > 0 && entries % pages == 0, "opaque entries must divide kernel pages for tag=%s", tag.c_str());
        entries /= pages;
    }
    return entries;
}

namespace {

void registerCacheGroupType(pybind11::module& m) {
    try {
        auto config_m            = pybind11::module_::import("libth_transformer_config");
        m.attr("CacheGroupType") = config_m.attr("CacheGroupType");
        return;
    } catch (const pybind11::error_already_set& e) {
        PyErr_Clear();
    }

    pybind11::enum_<rtp_llm::CacheGroupType>(m, "CacheGroupType")
        .value("LINEAR", rtp_llm::CacheGroupType::LINEAR)
        .value("FULL", rtp_llm::CacheGroupType::FULL)
        .value("SWA", rtp_llm::CacheGroupType::SWA)
        .export_values();
}

}  // namespace

void registerPyOpDefs(pybind11::module& m) {
    registerCacheGroupType(m);

    pybind11::class_<rtp_llm::LinearReplayInputs>(m, "LinearReplayInputs")
        .def(pybind11::init<>())
        .def_readwrite("slot_ids", &rtp_llm::LinearReplayInputs::slot_ids)
        .def_readwrite("active_block_ids", &rtp_llm::LinearReplayInputs::active_block_ids)
        .def_readwrite("prev_accept_lengths", &rtp_llm::LinearReplayInputs::prev_accept_lengths)
        .def_readwrite("history_valid_lengths", &rtp_llm::LinearReplayInputs::history_valid_lengths)
        .def_readwrite("history_log_banks", &rtp_llm::LinearReplayInputs::history_log_banks)
        .def_readwrite("init_kinds", &rtp_llm::LinearReplayInputs::init_kinds)
        .def_readwrite("state_read_block_ids", &rtp_llm::LinearReplayInputs::state_read_block_ids)
        .def_readwrite("anchor_processed_lengths", &rtp_llm::LinearReplayInputs::anchor_processed_lengths);

    pybind11::class_<LinearReplayLayerCache>(m, "LinearReplayLayerCache")
        .def(pybind11::init<>())
        .def_readwrite("k", &LinearReplayLayerCache::k)
        .def_readwrite("u", &LinearReplayLayerCache::u)
        .def_readwrite("g", &LinearReplayLayerCache::g)
        .def_readwrite("conv_inputs", &LinearReplayLayerCache::conv_inputs);

    pybind11::class_<LayerKVCache>(m, "LayerKVCache")
        .def(pybind11::init<>())
        .def(pybind11::init([](torch::Tensor    kv_cache_base,
                               int              seq_size_per_block,
                               int              layer_id,
                               std::string      tag,
                               pybind11::object kv_scale_base) {
                 torch::Tensor scale;
                 if (!kv_scale_base.is_none()) {
                     scale = kv_scale_base.cast<torch::Tensor>();
                 }
                 return LayerKVCache(
                     std::move(kv_cache_base), seq_size_per_block, layer_id, std::move(tag), std::move(scale));
             }),
             pybind11::arg("kv_cache_base"),
             pybind11::arg("seq_size_per_block"),
             pybind11::arg("layer_id")      = -1,
             pybind11::arg("tag")           = "default",
             pybind11::arg("kv_scale_base") = pybind11::none())
        .def_readwrite("kv_cache_base", &LayerKVCache::kv_cache_base, "Key/value cache tensor (per-layer view)")
        .def_readwrite("kv_scale_base", &LayerKVCache::kv_scale_base, "Key/value cache scale tensor")
        .def_readwrite("linear_replay", &LayerKVCache::linear_replay)
        .def_readonly("seq_size_per_block", &LayerKVCache::seq_size_per_block, "Sequence size per block")
        .def_readonly("layer_id", &LayerKVCache::layer_id, "Model-local (stage-local) layer id")
        .def_readonly("group_id", &LayerKVCache::group_id, "Physical cache group index")
        .def_readonly("tag", &LayerKVCache::tag, "Cache group tag");

    pybind11::class_<KVCache>(m, "KVCache")
        .def_property_readonly("group_tags", &KVCache::groupTags, "Cache group tags in topology publication order")
        .def_property_readonly("layer_count", &KVCache::layerCount, "Number of model-local cache layers")
        .def("get_layer_cache",
             static_cast<LayerKVCache (KVCache::*)(int) const>(&KVCache::getLayerCache),
             "Return a per-layer LayerKVCache for the given model-local layer id")
        .def("get_layer_cache",
             static_cast<LayerKVCache (KVCache::*)(int, const std::string&) const>(&KVCache::getLayerCache),
             "Return a LayerKVCache for the given layer and tag")
        .def("get_layer_cache_groups",
             &KVCache::getLayerCacheGroups,
             "Return every valid LayerKVCache group owned by the layer")
        .def("get_seq_size_per_block",
             &KVCache::getSeqSizePerBlock,
             "Return the physical sequence size per block for a cache tag")
        .def("get_kernel_seq_size_per_block",
             &KVCache::getKernelSeqSizePerBlock,
             "Return the kernel sequence size per block for a cache tag")
        .def("get_entries_per_block",
             &KVCache::getEntriesPerBlock,
             "Return opaque logical entries per layer-cache block, excluding padding; zero for other specs");

    pybind11::class_<PyModelInitResources>(m, "PyModelInitResources")
        .def(pybind11::init<>())
        .def_readonly("kv_cache", &PyModelInitResources::kv_cache, "KV cache for all layers")
        .def_readonly("is_speculative", &PyModelInitResources::is_speculative)
        .def_readonly("is_decode_role", &PyModelInitResources::is_decode_role)
        .def_readonly("max_context_batch_size", &PyModelInitResources::max_context_batch_size);

    pybind11::class_<PyDraftInitResources>(m, "PyDraftInitResources")
        .def(pybind11::init<>())
        .def_readwrite("max_target_n_blocks", &PyDraftInitResources::max_target_n_blocks)
        .def_readwrite("shared_target_kv_aliased", &PyDraftInitResources::shared_target_kv_aliased)
        .def_readwrite("is_commit_wrapper", &PyDraftInitResources::is_commit_wrapper);

    pybind11::class_<caffe2::TypeMeta>(m, "TypeMeta").def(pybind11::init<>());

    m.def(
        "get_typemeta",
        [](const torch::Tensor& tensor) { return torch::scalarTypeToTypeMeta(tensor.scalar_type()); },
        "Convert tensor dtype to TypeMeta");

    m.def(
        "get_scalar_type",
        [](caffe2::TypeMeta dtype) { return dtype.toScalarType(); },
        "Convert TypeMeta to scalar type");

    pybind11::class_<PyCacheStoreInputs>(m, "PyCacheStoreInputs").def(pybind11::init<>());

    pybind11::class_<rtp_llm::CacheStoreWriter, std::shared_ptr<rtp_llm::CacheStoreWriter>>(m, "CacheStoreWriter")
        .def("write", &rtp_llm::CacheStoreWriter::write);

    pybind11::class_<rtp_llm::ParamsBase, std::shared_ptr<rtp_llm::ParamsBase>>(m, "ParamsBase")
        .def(pybind11::init<>())
        .def(
            "fill_params",
            [](rtp_llm::ParamsBase& self,
               torch::Tensor        sequence_lengths,
               torch::Tensor        input_lengths,
               torch::Tensor        kv_cache_block_id_host,
               int                  batch_size,
               int                  seq_size_per_block) {
                self.fillParams(
                    sequence_lengths, input_lengths, kv_cache_block_id_host, batch_size, seq_size_per_block);
            },
            pybind11::arg("sequence_lengths"),
            pybind11::arg("input_lengths"),
            pybind11::arg("kv_cache_block_id_host"),
            pybind11::arg("batch_size"),
            pybind11::arg("seq_size_per_block"),
            "Fill parameters for CUDA graph execution");

    pybind11::class_<PyPrefillCudaGaphCopyParams>(m, "PyPrefillCudaGaphCopyParams")
        .def(pybind11::init<>())
        .def_readwrite("cuda_graph_prefill_batch_size", &PyPrefillCudaGaphCopyParams::cuda_graph_prefill_batch_size)
        .def_readwrite("max_seq_len", &PyPrefillCudaGaphCopyParams::max_seq_len)
        .def_readwrite("max_batch_size", &PyPrefillCudaGaphCopyParams::max_batch_size);

    pybind11::class_<PyContextParallelParams>(m, "PyContextParallelParams")
        .def(pybind11::init<>())
        .def("__copy__", [](const PyContextParallelParams& params) { return params; })
        .def_readwrite("prefill_qkv_restore_indice_cpu", &PyContextParallelParams::prefill_qkv_restore_indice_cpu)
        .def_readwrite("prefill_qkv_padding_mask_cpu", &PyContextParallelParams::prefill_qkv_padding_mask_cpu)
        .def_readwrite("prefill_mm_spans", &PyContextParallelParams::prefill_mm_spans)
        .def_readwrite("prefill_cp_padding_lengths", &PyContextParallelParams::prefill_cp_padding_lengths)
        .def_readwrite("prefill_cp_chunk_lengths", &PyContextParallelParams::prefill_cp_chunk_lengths)
        .def_readwrite("prefill_shuffle_indices", &PyContextParallelParams::prefill_shuffle_indices)
        .def_readwrite("prefill_qkv_restore_indice", &PyContextParallelParams::prefill_qkv_restore_indice)
        .def_readwrite("prefill_qkv_padding_mask", &PyContextParallelParams::prefill_qkv_padding_mask)
        .def_readwrite("prefill_actual_input_lengths_cpu", &PyContextParallelParams::prefill_actual_input_lengths_cpu)
        .def_readwrite("prefill_prefix_lengths_cpu", &PyContextParallelParams::prefill_prefix_lengths_cpu);

    pybind11::class_<PyAttentionInputs>(m, "PyAttentionInputs")
        .def(pybind11::init<>())
        .def_readwrite("is_prefill", &PyAttentionInputs::is_prefill)
        .def_readwrite("is_cuda_graph", &PyAttentionInputs::is_cuda_graph)
        .def_readwrite("is_target_verify", &PyAttentionInputs::is_target_verify)
        .def_readwrite("is_draft_extend", &PyAttentionInputs::is_draft_extend)
        .def_readwrite("linear_replay", &PyAttentionInputs::linear_replay)
        .def_readwrite("is_packed_target_verify", &PyAttentionInputs::is_packed_target_verify)
        .def_readwrite("prefix_lengths", &PyAttentionInputs::prefix_lengths)
        .def_readwrite("sequence_lengths", &PyAttentionInputs::sequence_lengths)
        .def_readwrite("input_lengths", &PyAttentionInputs::input_lengths)
        .def_readwrite("mtp_indexer_seed_rows", &PyAttentionInputs::mtp_indexer_seed_rows)
        .def_readwrite("kv_cache_kernel_block_id", &PyAttentionInputs::kv_cache_kernel_block_id)
        .def_readwrite("kv_cache_kernel_block_id_device", &PyAttentionInputs::kv_cache_kernel_block_id_device)
        .def_readwrite("kv_cache_block_id", &PyAttentionInputs::kv_cache_block_id)
        .def_readwrite("kv_cache_block_id_device", &PyAttentionInputs::kv_cache_block_id_device)
        .def_readwrite("dtype", &PyAttentionInputs::dtype)
        .def_readwrite("cu_seqlens_device", &PyAttentionInputs::cu_seqlens_device)
        .def_readwrite("cu_seqlens", &PyAttentionInputs::cu_seqlens)
        .def_readwrite("cu_kv_seqlens_device", &PyAttentionInputs::cu_kv_seqlens_device)
        .def_readwrite("context_total_kv_length", &PyAttentionInputs::context_total_kv_length)
        .def_readwrite("total_tokens", &PyAttentionInputs::total_tokens)
        .def_readwrite("padding_offset", &PyAttentionInputs::padding_offset)
        .def_readwrite("is_s_padded", &PyAttentionInputs::is_s_padded)
        .def_readonly("prefix_lengths_device", &PyAttentionInputs::prefix_lengths_device)
        .def_readwrite("sequence_lengths_plus_1_device", &PyAttentionInputs::sequence_lengths_plus_1_device)
        .def_readonly("input_lengths_device", &PyAttentionInputs::input_lengths_device)
        .def_readwrite("decode_cu_seqlens_device", &PyAttentionInputs::decode_cu_seqlens_device)
        .def_readwrite("decode_cu_seqlens", &PyAttentionInputs::decode_cu_seqlens)
        .def_readonly("cache_store_inputs", &PyAttentionInputs::cache_store_inputs)
        .def_readonly("cache_store_writer", &PyAttentionInputs::cache_store_writer)
        .def_readwrite("context_parallel_info", &PyAttentionInputs::context_parallel_info)
        .def_readwrite("combo_position_ids", &PyAttentionInputs::combo_position_ids)
        .def("__repr__", [](const PyAttentionInputs& self) { return "PyAttentionInputs"; })
        .def_readwrite("prefill_cuda_graph_copy_params", &PyAttentionInputs::prefill_cuda_graph_copy_params)
        .def_readwrite("headwise_config", &PyAttentionInputs::headwise_config)
        .def("__copy__", [](const PyAttentionInputs& self) { return PyAttentionInputs(self); });

    pybind11::class_<BertEmbeddingInputs>(m, "BertEmbeddingInputs")
        .def(pybind11::init<>())
        .def(pybind11::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, float>(),
             pybind11::arg("combo_position_ids")     = torch::empty(0),
             pybind11::arg("position_encoding")      = torch::empty(0),
             pybind11::arg("combo_tokens_type_ids")  = torch::empty(0),
             pybind11::arg("token_type_embedding")   = torch::empty(0),
             pybind11::arg("input_embedding_scalar") = 1.0f)
        .def_readwrite("combo_position_ids", &BertEmbeddingInputs::combo_position_ids, "Combined position IDs tensor")
        .def_readwrite("position_encoding", &BertEmbeddingInputs::position_encoding, "Position encoding tensor")
        .def_readwrite(
            "combo_tokens_type_ids", &BertEmbeddingInputs::combo_tokens_type_ids, "Combined token type IDs tensor")
        .def_readwrite(
            "token_type_embedding", &BertEmbeddingInputs::token_type_embedding, "Token type embedding tensor")
        .def_readwrite(
            "input_embedding_scalar", &BertEmbeddingInputs::input_embedding_scalar, "Input embedding scalar value")
        .def("__repr__", [](const BertEmbeddingInputs& self) { return "BertEmbeddingInputs"; });

    pybind11::class_<PyEmbeddingInputs>(m, "PyEmbeddingInputs")
        .def(pybind11::init<>())
        .def_readwrite(
            "combo_tokens_type_ids", &PyEmbeddingInputs::combo_tokens_type_ids, "Combined token type IDs tensor")
        .def_readwrite("text_tokens_mask", &PyEmbeddingInputs::text_tokens_mask, "Text tokens mask tensor")
        .def("__repr__", [](const PyEmbeddingInputs& self) { return "PyEmbeddingInputs"; });

    pybind11::class_<PyMultimodalInputs>(m, "PyMultimodalInputs")
        .def(pybind11::init<>())
        .def_readwrite("mm_features_spans", &PyMultimodalInputs::mm_features_spans)
        .def_readwrite("multimodal_features", &PyMultimodalInputs::multimodal_features, "Multimodal features tensor")
        .def_readwrite(
            "mm_features_locs", &PyMultimodalInputs::mm_features_locs, "Multimodal features locations tensor")
        .def_readwrite(
            "mm_extra_input", &PyMultimodalInputs::mm_extra_input, "Multimodal model-specific extra input tensor")
        .def("__repr__", [](const PyMultimodalInputs& self) { return "PyMultimodalInputs"; });

    pybind11::class_<PyDraftSamplingInputs>(m, "PyDraftSamplingInputs")
        .def(pybind11::init<>())
        .def(pybind11::init([](std::optional<torch::Tensor> temperatures,
                               std::optional<torch::Tensor> top_k,
                               std::optional<torch::Tensor> top_p,
                               std::optional<torch::Tensor> anchors,
                               bool                         do_sample) {
                 PyDraftSamplingInputs result;
                 result.temperatures = temperatures.value_or(torch::Tensor());
                 result.top_k        = top_k.value_or(torch::Tensor());
                 result.top_p        = top_p.value_or(torch::Tensor());
                 result.anchors      = anchors.value_or(torch::Tensor());
                 result.do_sample    = do_sample;
                 return result;
             }),
             pybind11::arg("temperatures") = std::nullopt,
             pybind11::arg("top_k")        = std::nullopt,
             pybind11::arg("top_p")        = std::nullopt,
             pybind11::arg("anchors")      = std::nullopt,
             pybind11::arg("do_sample")    = false)
        .def_property(
            "temperatures",
            [](const PyDraftSamplingInputs& self) -> std::optional<torch::Tensor> {
                return self.temperatures.defined() ? std::optional<torch::Tensor>(self.temperatures) : std::nullopt;
            },
            [](PyDraftSamplingInputs& self, std::optional<torch::Tensor> v) {
                self.temperatures = v.value_or(torch::Tensor());
            })
        .def_property(
            "top_k",
            [](const PyDraftSamplingInputs& self) -> std::optional<torch::Tensor> {
                return self.top_k.defined() ? std::optional<torch::Tensor>(self.top_k) : std::nullopt;
            },
            [](PyDraftSamplingInputs& self, std::optional<torch::Tensor> v) {
                self.top_k = v.value_or(torch::Tensor());
            })
        .def_property(
            "top_p",
            [](const PyDraftSamplingInputs& self) -> std::optional<torch::Tensor> {
                return self.top_p.defined() ? std::optional<torch::Tensor>(self.top_p) : std::nullopt;
            },
            [](PyDraftSamplingInputs& self, std::optional<torch::Tensor> v) {
                self.top_p = v.value_or(torch::Tensor());
            })
        .def_property(
            "anchors",
            [](const PyDraftSamplingInputs& self) -> std::optional<torch::Tensor> {
                return self.anchors.defined() ? std::optional<torch::Tensor>(self.anchors) : std::nullopt;
            },
            [](PyDraftSamplingInputs& self, std::optional<torch::Tensor> v) {
                self.anchors = v.value_or(torch::Tensor());
            })
        .def_readwrite("do_sample", &PyDraftSamplingInputs::do_sample)
        .def("defined", &PyDraftSamplingInputs::defined);

    pybind11::class_<PyModelInputs>(m, "PyModelInputs")
        .def(pybind11::init<>())
        .def(pybind11::init([](torch::Tensor       input_ids,
                               torch::Tensor       input_hiddens,
                               torch::Tensor       combo_position_ids,
                               PyEmbeddingInputs   embedding_inputs,
                               PyMultimodalInputs  multimodal_inputs,
                               pybind11::object    attention_inputs,
                               BertEmbeddingInputs bert_embedding_inputs) {
                 PyModelInputs result;
                 result.input_ids             = std::move(input_ids);
                 result.input_hiddens         = std::move(input_hiddens);
                 result.combo_position_ids    = std::move(combo_position_ids);
                 result.embedding_inputs      = std::move(embedding_inputs);
                 result.multimodal_inputs     = std::move(multimodal_inputs);
                 result.bert_embedding_inputs = std::move(bert_embedding_inputs);
                 if (pybind11::isinstance<PyAttentionInputs>(attention_inputs)) {
                     result.attention_inputs = attention_inputs.cast<PyAttentionInputs>();
                 } else {
                     result.attention_inputs_by_tag = attention_inputs.cast<AttentionInputsByTag>();
                     RTP_LLM_CHECK_WITH_INFO(!result.attention_inputs_by_tag.empty(),
                                             "attention_inputs tag map must not be empty");
                     result.attention_inputs = result.attention_inputs_by_tag.begin()->second;
                 }
                 return result;
             }),
             pybind11::arg("input_ids")             = torch::empty(0),
             pybind11::arg("input_hiddens")         = torch::empty(0),
             pybind11::arg("combo_position_ids")    = torch::empty(0),
             pybind11::arg("embedding_inputs")      = PyEmbeddingInputs(),
             pybind11::arg("multimodal_inputs")     = PyMultimodalInputs(),
             pybind11::arg("attention_inputs")      = PyAttentionInputs(),
             pybind11::arg("bert_embedding_inputs") = BertEmbeddingInputs())
        .def_readwrite("need_all_logits", &PyModelInputs::need_all_logits)
        .def_readwrite("need_all_hidden_states", &PyModelInputs::need_all_hidden_states)
        .def_readwrite("engram_token_windows", &PyModelInputs::engram_token_windows)
        .def_readwrite("engram_token_windows_host",
                       &PyModelInputs::engram_token_windows_host,
                       "CP-local host history retained only for normal prefill")
        .def_readwrite("expert_token_counts", &PyModelInputs::expert_token_counts)
        .def_readwrite("input_ids", &PyModelInputs::input_ids, "Input token IDs tensor")
        .def_readwrite("input_ids_host", &PyModelInputs::input_ids_host, "Optional host input token IDs")
        .def_readwrite("text_tokens_mask_host", &PyModelInputs::text_tokens_mask_host, "Optional host text token mask")
        .def_readwrite("input_hiddens", &PyModelInputs::input_hiddens, "Input hidden states tensor")
        .def_readwrite("combo_position_ids", &PyModelInputs::combo_position_ids, "Combo position IDs tensor")
        .def_readwrite("embedding_inputs", &PyModelInputs::embedding_inputs, "Embedding inputs structure")
        .def_readwrite("multimodal_inputs", &PyModelInputs::multimodal_inputs, "Multimodal inputs structure")
        .def_property(
            "attention_inputs",
            [](PyModelInputs& self) -> pybind11::object {
                if (!self.attention_inputs_by_tag.empty()) {
                    pybind11::dict result;
                    for (auto& [tag, inputs] : self.attention_inputs_by_tag) {
                        result[pybind11::str(tag)] = pybind11::cast(
                            &inputs, pybind11::return_value_policy::reference_internal, pybind11::cast(&self));
                    }
                    return std::move(result);
                }
                return pybind11::cast(
                    &self.attention_inputs, pybind11::return_value_policy::reference_internal, pybind11::cast(&self));
            },
            [](PyModelInputs& self, pybind11::object value) {
                if (pybind11::isinstance<PyAttentionInputs>(value)) {
                    self.attention_inputs        = value.cast<PyAttentionInputs>();
                    self.attention_inputs_by_tag = {};
                    return;
                }
                auto by_tag = value.cast<AttentionInputsByTag>();
                RTP_LLM_CHECK_WITH_INFO(!by_tag.empty(), "attention_inputs tag map must not be empty");
                self.attention_inputs        = by_tag.begin()->second;
                self.attention_inputs_by_tag = std::move(by_tag);
            },
            "A PyAttentionInputs value or a tag-to-PyAttentionInputs mapping")
        .def_readwrite(
            "bert_embedding_inputs", &PyModelInputs::bert_embedding_inputs, "BERT embedding inputs structure")
        .def_readwrite("capture_hidden_states",
                       &PyModelInputs::capture_hidden_states,
                       "Capture configured hidden states for this homogeneous target-prefill batch")
        .def_readwrite("pp_intermediates",
                       &PyModelInputs::pp_intermediates,
                       "PP stage-boundary tensors from the upstream stage (empty under pp_size=1)")
        .def_readwrite("draft_sampling_inputs",
                       &PyModelInputs::draft_sampling_inputs,
                       "Optional per-request draft sampling metadata for owns_draft_sampling=True");

    pybind11::class_<PyModelOutputs>(m, "PyModelOutputs")
        .def(pybind11::init<>(), "Default constructor")
        .def(pybind11::init<torch::Tensor>(), pybind11::arg("hidden_states"), "Initialize with hidden states tensor")
        .def(pybind11::init<torch::Tensor, torch::Tensor>(),
             pybind11::arg("hidden_states"),
             pybind11::arg("mtp_target_hidden_states"),
             "Initialize with hidden states and speculative target features")
        .def(pybind11::init<torch::Tensor, torch::Tensor, torch::Tensor>(),
             pybind11::arg("hidden_states"),
             pybind11::arg("mtp_target_hidden_states"),
             pybind11::arg("dspark_confidence_hidden_logits"),
             "Initialize with hidden states, target features and scalar V4.1 confidence contributions")
        .def(pybind11::init([](std::optional<torch::Tensor> hidden_states,
                               std::optional<torch::Tensor> mtp_target_hidden_states,
                               PPIntermediates              pp_intermediates,
                               std::optional<torch::Tensor> logits,
                               std::optional<torch::Tensor> draft_tokens,
                               std::optional<torch::Tensor> draft_probs,
                               bool                         draft_token_ids_are_point_mass,
                               std::optional<torch::Tensor> dspark_confidence_hidden_logits) {
                 PyModelOutputs out(hidden_states.value_or(torch::Tensor()),
                                    mtp_target_hidden_states.value_or(torch::Tensor()),
                                    std::move(pp_intermediates),
                                    logits.value_or(torch::Tensor()),
                                    draft_tokens.value_or(torch::Tensor()),
                                    draft_probs.value_or(torch::Tensor()),
                                    draft_token_ids_are_point_mass);
                 out.dspark_confidence_hidden_logits = dspark_confidence_hidden_logits.value_or(torch::Tensor());
                 return out;
             }),
             pybind11::arg("hidden_states")                   = std::nullopt,
             pybind11::arg("mtp_target_hidden_states")        = std::nullopt,
             pybind11::arg("pp_intermediates")                = PPIntermediates(),
             pybind11::arg("logits")                          = std::nullopt,
             pybind11::arg("draft_tokens")                    = std::nullopt,
             pybind11::arg("draft_probs")                     = std::nullopt,
             pybind11::arg("draft_token_ids_are_point_mass")  = false,
             pybind11::arg("dspark_confidence_hidden_logits") = std::nullopt)
        .def_property(
            "hidden_states",
            [](const PyModelOutputs& self) -> std::optional<torch::Tensor> {
                return self.hidden_states.defined() ? std::optional<torch::Tensor>(self.hidden_states) : std::nullopt;
            },
            [](PyModelOutputs& self, std::optional<torch::Tensor> v) {
                self.hidden_states = v.value_or(torch::Tensor());
            },
            "Hidden states output tensor")
        .def_readwrite("captured_hidden_states",
                       &PyModelOutputs::captured_hidden_states,
                       "Optional packed hidden states for capture side path")
        .def_readwrite("capture_error", &PyModelOutputs::capture_error, "Recoverable capture-side diagnostic")
        .def_property(
            "mtp_target_hidden_states",
            [](const PyModelOutputs& self) -> std::optional<torch::Tensor> {
                return self.mtp_target_hidden_states.defined()
                           ? std::optional<torch::Tensor>(self.mtp_target_hidden_states)
                           : std::nullopt;
            },
            [](PyModelOutputs& self, std::optional<torch::Tensor> v) {
                self.mtp_target_hidden_states = v.value_or(torch::Tensor());
            },
            "Optional target features consumed by speculative decoding")
        .def_readwrite("pp_intermediates",
                       &PyModelOutputs::pp_intermediates,
                       "PP stage-boundary tensors to send to the downstream stage (empty on last stage)")
        .def_readwrite("dspark_confidence_hidden_logits",
                       &PyModelOutputs::dspark_confidence_hidden_logits,
                       "Optional FP32 [tokens, 1] pre-norm hidden contribution to V4.1 confidence logits")
        .def_property(
            "logits",
            [](const PyModelOutputs& self) -> std::optional<torch::Tensor> {
                return self.logits.defined() ? std::optional<torch::Tensor>(self.logits) : std::nullopt;
            },
            [](PyModelOutputs& self, std::optional<torch::Tensor> v) { self.logits = v.value_or(torch::Tensor()); },
            "Optional Python-computed logits tensor")
        .def_property(
            "draft_tokens",
            [](const PyModelOutputs& self) -> std::optional<torch::Tensor> {
                return self.draft_tokens.defined() ? std::optional<torch::Tensor>(self.draft_tokens) : std::nullopt;
            },
            [](PyModelOutputs& self, std::optional<torch::Tensor> v) {
                self.draft_tokens = v.value_or(torch::Tensor());
            },
            "Optional Python-sampled draft token IDs")
        .def_property(
            "draft_probs",
            [](const PyModelOutputs& self) -> std::optional<torch::Tensor> {
                return self.draft_probs.defined() ? std::optional<torch::Tensor>(self.draft_probs) : std::nullopt;
            },
            [](PyModelOutputs& self, std::optional<torch::Tensor> v) {
                self.draft_probs = v.value_or(torch::Tensor());
            },
            "Optional Python-computed draft probabilities")
        .def_readwrite("draft_token_ids_are_point_mass",
                       &PyModelOutputs::draft_token_ids_are_point_mass,
                       "Explicit point-mass flag for draft_tokens");
}

}  // namespace torch_ext
