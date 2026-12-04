#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cuda_graph/combo_position_ids_validation.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_internal.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_direct_prepare.h"
#endif

#include <algorithm>
#include <c10/core/InferenceMode.h>
#include <limits>
#include <string>
#include <vector>

using namespace torch_ext;

namespace rtp_llm {

using cuda_graph_internal::ScopedCudaGraphWarmupForwardFlag;
using cuda_graph_internal::ScopedEnvFlag;

namespace {

struct DirectImplEntry {
    std::string       tag;
    py::object        impl;
    at::Tensor        expected_bt;
    PyAttentionInputs attn_inputs;
};

bool isValidI32Vec(const at::Tensor& t, int64_t min_len, const c10::Device& dev, bool exact = false) {
    return t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.dim() == 1
           && t.device() == dev && (exact ? t.numel() == min_len : t.numel() >= min_len) && t.numel() <= INT32_MAX;
}

bool isValid2DCuda(const at::Tensor& t, int64_t min_rows, const c10::Device& dev, bool i32_contig = false) {
    return t.defined() && t.is_cuda() && t.device() == dev && t.dim() == 2 && t.size(0) >= min_rows
           && (!i32_contig || (t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.size(1) > 0
                               && t.size(0) <= INT32_MAX && t.size(1) <= INT32_MAX));
}

int32_t findBtIdx(const std::vector<CaptureMemoryHold::DirectStep0BlockTableDst>& tables, const std::string& tag) {
    for (size_t i = 0; i < tables.size(); ++i) if (tables[i].tag == tag) return static_cast<int32_t>(i);
    return -1;
}

template<typename VerifyFn>
bool extractDirectImplEntries(const CaptureMemoryHold& mh, std::vector<DirectImplEntry>& out, VerifyFn&& verify_tagged) {
    const auto& pmi = mh.py_model_inputs_;
    if (py::isinstance<py::dict>(mh.attn_pyobj_)) {
        auto d = mh.attn_pyobj_.cast<py::dict>();
        if (pmi.attention_inputs_by_tag.empty() || d.empty()) return false;
        for (auto item : d) {
            const auto tag = py::cast<std::string>(item.first);
            const auto it = pmi.attention_inputs_by_tag.find(tag);
            if (it == pmi.attention_inputs_by_tag.end() || !verify_tagged(it->second)) return false;
            out.push_back({tag, py::reinterpret_borrow<py::object>(item.second), it->second.kv_cache_kernel_block_id_device, it->second});
        }
        return true;
    }
    if (!pmi.attention_inputs_by_tag.empty()) return false;
    out.push_back({"", mh.attn_pyobj_, pmi.attention_inputs.kv_cache_kernel_block_id_device, pmi.attention_inputs});
    return true;
}
bool registerDirectKvOffsetTarget(const at::Tensor& kv_off, int64_t cg_n, int32_t bt_idx, int32_t bt_cols, const c10::Device& dev,
                                  std::vector<CaptureMemoryHold::DirectStep0KvOffsetTarget>& targets, std::vector<at::Tensor>& buffers) {
    if (!kv_off.defined() || !kv_off.is_cuda() || kv_off.scalar_type() != torch::kInt32 || !kv_off.is_contiguous() || kv_off.device() != dev) return false;
    const bool v3 = kv_off.dim() == 3 && kv_off.size(0) == cg_n && kv_off.size(1) == 2 && kv_off.size(2) == bt_cols;
    const bool v4 = kv_off.dim() == 4 && kv_off.size(0) == cg_n && kv_off.size(1) == 1 && kv_off.size(2) == 2 && kv_off.size(3) == bt_cols;
    if (!v3 && !v4) return false;
    int32_t* ptr = kv_off.data_ptr<int32_t>();
    for (const auto& e : targets) if (e.ptr == ptr) return true;
    targets.push_back({ptr, bt_idx, static_cast<int32_t>(cg_n), bt_cols}); buffers.push_back(kv_off); return true;
}
bool collectDirectSpecs(const std::vector<DirectImplEntry>& entries, int64_t captured_bs, bool expect_decode, bool is_draft_extend, int pos_factor,
                        const c10::Device& dev, const std::vector<CaptureMemoryHold::DirectStep0BlockTableDst>* pre_bts,
                        std::vector<at::Tensor>& fmha_bufs, std::vector<at::Tensor>& rope_bufs, std::vector<at::Tensor>& kv_off_bufs,
                        std::vector<CaptureMemoryHold::DirectStep0SeqTarget>& seq_targets,
                        std::vector<CaptureMemoryHold::DirectStep0KvOffsetTarget>& kv_off_targets,
                        std::vector<std::pair<std::string, const int32_t*>>* kv_bt_refs, bool& exact_step0_ok) {
    for (const auto& entry : entries) {
        const auto& impl = entry.impl;
        const auto& exp_bt = entry.expected_bt;
        if (!impl || impl.is_none() || !py::hasattr(impl, "direct_graph_replay_spec") || !py::hasattr(impl, "prepare_cuda_graph")) return false;
        py::object spec_obj = impl.attr("direct_graph_replay_spec")(entry.attn_inputs, py::arg("is_draft_extend") = is_draft_extend, py::arg("position_id_len_factor") = pos_factor);
        if (spec_obj.is_none()) return false;
        auto spec = spec_obj.cast<PyDirectGraphReplaySpec>();
        const int64_t cg_n = spec.cg_n > 0 ? spec.cg_n : captured_bs;
        if (spec.is_decode != expect_decode || cg_n < captured_bs || !isValidI32Vec(spec.fmha_seq_lens, cg_n, dev)) return false;
        if (spec.fmha_seq_lens.numel() != cg_n || cg_n > INT32_MAX) exact_step0_ok = false;
        else seq_targets.push_back({spec.fmha_seq_lens.data_ptr<int32_t>(), static_cast<int32_t>(cg_n), false});
        if (spec.fmha_block_tables.defined() && (!spec.fmha_block_tables.is_cuda() || !exp_bt.defined() || spec.fmha_block_tables.data_ptr() != exp_bt.data_ptr())) exact_step0_ok = false;
        fmha_bufs.push_back(std::move(spec.fmha_seq_lens));
        int32_t bt_idx = 0, bt_cols = 0;
        if (pre_bts) {
            bt_idx = findBtIdx(*pre_bts, entry.tag);
            if (bt_idx < 0 || !exp_bt.defined() || exp_bt.data_ptr() != (*pre_bts)[bt_idx].ptr) return false;
            bt_cols = (*pre_bts)[bt_idx].cols;
        } else if (spec.kv_cache_offset.defined()) {
            if (!isValid2DCuda(exp_bt, 1, dev, true)) return false;
            bt_cols = static_cast<int32_t>(exp_bt.size(1));
        }
        if (spec.kv_cache_offset.defined()) {
            if (cg_n > INT32_MAX) return false;
            const size_t prev = kv_off_targets.size();
            if (!registerDirectKvOffsetTarget(spec.kv_cache_offset, cg_n, bt_idx, bt_cols, dev, kv_off_targets, kv_off_bufs)) return false;
            if (kv_bt_refs && kv_off_targets.size() > prev) kv_bt_refs->emplace_back(entry.tag, exp_bt.data_ptr<int32_t>());
        }
        if (expect_decode && spec.rope_seq_lens.defined()) {
            if (!isValidI32Vec(spec.rope_seq_lens, cg_n, dev)) return false;
            if (spec.rope_seq_lens.numel() != cg_n || cg_n > INT32_MAX) exact_step0_ok = false;
            else seq_targets.push_back({spec.rope_seq_lens.data_ptr<int32_t>(), static_cast<int32_t>(cg_n), true});
            rope_bufs.push_back(std::move(spec.rope_seq_lens));
        }
    }
    return true;
}

#if USING_CUDA
bool populateCommonMeta(const CaptureMemoryHold& mh, int64_t min_rows, int64_t pos_tok, int pos_factor,
                        const std::vector<std::string>& tags, const c10::Device& dev,
                        bool need_hiddens, bool need_bts, CaptureMemoryHold::DirectCommonCache& c) {
    const auto& pmi = mh.py_model_inputs_;
    if (need_hiddens && pmi.input_hiddens.defined() && pmi.input_hiddens.numel() > 0) {
        const auto& h = pmi.input_hiddens;
        if (!isValid2DCuda(h, min_rows, dev) || !h.is_contiguous() || h.size(1) <= 0 || h.nbytes() <= 0) return false;
        c.has_hiddens = true; c.hiddens_ptr = h.data_ptr(); c.cap_hiddens_rows = h.size(0); c.hiddens_cols = h.size(1);
        c.cap_hiddens_bytes = static_cast<int64_t>(h.nbytes()); c.hiddens_elem_size = h.element_size(); c.hiddens_dtype = h.scalar_type();
    }
    if (pos_factor > 0) {
        if (!isValidI32Vec(pmi.combo_position_ids, pos_tok * static_cast<int64_t>(pos_factor), dev)) return false;
        c.pos_ids_ptr = pmi.combo_position_ids.data_ptr<int32_t>(); c.cap_pos_ids = static_cast<int32_t>(pmi.combo_position_ids.numel());
    }
    if (need_bts) {
        if (tags.size() <= 1) {
            const auto& bt = pmi.attention_inputs.kv_cache_kernel_block_id_device;
            if (!pmi.attention_inputs_by_tag.empty() || !isValid2DCuda(bt, min_rows, dev, true)) return false;
            c.block_tables.push_back({"", bt.data_ptr<int32_t>(), static_cast<int32_t>(bt.size(0)), static_cast<int32_t>(bt.size(1))});
        } else {
            if (pmi.attention_inputs_by_tag.size() != tags.size() || tags.size() > static_cast<size_t>(kMaxDirectDecodeStep0BlockTables)) return false;
            for (const auto& tag : tags) {
                const auto it = pmi.attention_inputs_by_tag.find(tag);
                if (it == pmi.attention_inputs_by_tag.end() || !isValid2DCuda(it->second.kv_cache_kernel_block_id_device, min_rows, dev, true)) return false;
                const auto& bt = it->second.kv_cache_kernel_block_id_device;
                c.block_tables.push_back({tag, bt.data_ptr<int32_t>(), static_cast<int32_t>(bt.size(0)), static_cast<int32_t>(bt.size(1))});
            }
        }
    }
    return true;
}

bool validateAndBindDirectBlockTables(int bs, const CaptureMemoryHold::DirectCommonCache& c,
                                      const std::vector<std::pair<std::string, torch::Tensor>>& bt_by_tag,
                                      DirectDecodeStep0BlockTableDesc* out_descs) {
    if (bt_by_tag.size() != c.block_tables.size() || c.block_tables.size() > static_cast<size_t>(kMaxDirectDecodeStep0BlockTables)) return false;
    for (size_t i = 0; i < c.block_tables.size(); ++i) {
        const auto& dst = c.block_tables[i]; const torch::Tensor* src = nullptr;
        for (const auto& e : bt_by_tag) if (e.first == dst.tag) { src = &e.second; break; }
        if (!src || !src->defined() || !src->is_cuda() || src->scalar_type() != torch::kInt32 || src->device() != c.device
            || src->dim() != 2 || src->stride(1) != 1 || src->size(0) != bs || src->size(1) <= 0
            || src->stride(0) < src->size(1) || src->stride(0) > INT32_MAX || bs > dst.rows) return false;
        out_descs[i] = {src->data_ptr<int32_t>(), dst.ptr, static_cast<int32_t>(std::min<int64_t>(src->size(1), dst.cols)),
                        static_cast<int32_t>(src->stride(0)), dst.rows, dst.cols};
    }
    return true;
}

bool validateDirectHiddensReplayInput(const torch::Tensor& h, int64_t rows, const CaptureMemoryHold::DirectCommonCache& c) {
    const bool live = h.defined() && h.numel() > 0;
    if (live != c.has_hiddens) return false;
    return !live || (isValid2DCuda(h, rows, c.device) && h.is_contiguous() && h.size(0) == rows
                     && h.size(1) == c.hiddens_cols && h.scalar_type() == c.hiddens_dtype && rows <= c.cap_hiddens_rows);
}

bool validateComboPosAndTargets(int pos_factor, int tok_cnt, const torch::Tensor& combo_pos, const CaptureMemoryHold& mh,
                                const CaptureMemoryHold::DirectCommonCache& c, const int32_t* alias_ptr,
                                int32_t min_cg_n, size_t& pos_numel) {
    if (c.seq_targets.size() > static_cast<size_t>(kMaxDirectDecodeStep0SeqTargets)
        || c.kv_offset_targets.size() > static_cast<size_t>(kMaxDirectDecodeStep0SeqTargets)) return false;
    for (const auto& t : c.seq_targets) if (alias_ptr == t.ptr || min_cg_n > t.cg_n) return false;
    return pos_factor <= 0 || (validateComboPositionIdsForReplay(pos_factor, tok_cnt, combo_pos, mh.py_model_inputs_.combo_position_ids, pos_numel)
                               && static_cast<size_t>(combo_pos.numel()) == pos_numel
                               && combo_pos.device() == c.device && pos_numel <= static_cast<size_t>(c.cap_pos_ids));
}

template<typename ParamsT>
void bindCommonKernelTargets(const CaptureMemoryHold::DirectCommonCache& c, ParamsT& p, int32_t rope_mask) {
    p.num_seq_targets = static_cast<int32_t>(c.seq_targets.size());
    for (size_t i = 0; i < c.seq_targets.size(); ++i)
        p.seq_targets[i] = {c.seq_targets[i].ptr, c.seq_targets[i].cg_n, (rope_mask && c.seq_targets[i].is_rope_buf) ? 1 : 0};
    p.num_block_tables = static_cast<int32_t>(c.block_tables.size());
    p.num_kv_offset_targets = static_cast<int32_t>(c.kv_offset_targets.size());
    for (size_t j = 0; j < c.kv_offset_targets.size(); ++j)
        p.kv_offset_targets[j] = {c.kv_offset_targets[j].ptr, c.kv_offset_targets[j].block_table_idx, c.kv_offset_targets[j].rows, c.kv_offset_targets[j].cols};
}

bool validateLinearReplayTensors(const LinearReplayInputs& lr, int64_t groups, int64_t cols, const c10::Device& dev,
                                 const int32_t* const* alias_ptrs = nullptr) {
    const auto ts = lr.tensors();
    for (size_t i = 0; i < ts.size(); ++i) {
        const auto& t = *ts[i];
        if ((i == 1 || i == 6) ? (!t.defined() || !t.is_cuda() || t.scalar_type() != torch::kInt32 || t.device() != dev || t.dim() != 2
                                  || t.size(0) != groups || t.size(1) != cols || t.stride(1) != 1 || t.stride(0) < cols || t.stride(0) > INT32_MAX)
                               : !isValidI32Vec(t, cols, dev, true)) return false;
        if (alias_ptrs && t.data_ptr<int32_t>() == alias_ptrs[i]) return false;
    }
    return true;
}

bool buildDirectDecodeStep0KernelParams(int bs, int pos_factor, const CaptureMemoryHold& mh, const torch::Tensor& token_ids,
                                        const torch::Tensor& input_hiddens, const torch::Tensor& combo_pos,
                                        const torch::Tensor& seq_lens, const std::vector<std::pair<std::string, torch::Tensor>>& bt_by_tag,
                                        bool require_hiddens, DirectDecodeStep0GraphInputsParams& p) {
    const auto& c = mh.direct_step0_cache_;
    if (!isValidI32Vec(token_ids, bs, c.device, true) || bs > c.cap_input_ids || !isValidI32Vec(seq_lens, bs, c.device, true) || bs > c.cap_seq_plus_1) return false;
    const int32_t* src_seq = seq_lens.data_ptr<int32_t>();
    if (src_seq == c.seq_plus_1_ptr || (require_hiddens && !c.has_hiddens) || !validateDirectHiddensReplayInput(input_hiddens, bs, c)) return false;
    size_t pos_numel = 0;
    if (!validateComboPosAndTargets(pos_factor, bs, combo_pos, mh, c, src_seq, bs, pos_numel)
        || !validateAndBindDirectBlockTables(bs, c, bt_by_tag, p.block_tables)) return false;
    p.batch_size = bs; p.src_tokens = token_ids.data_ptr<int32_t>(); p.dst_input_ids = c.input_ids_ptr;
    p.cap_input_ids = c.cap_input_ids; p.src_seq_lens = src_seq; p.dst_seq_plus_1 = c.seq_plus_1_ptr; p.cap_seq_plus_1 = c.cap_seq_plus_1;
    if (pos_factor > 0 && c.pos_ids_ptr) { p.src_pos_ids = combo_pos.data_ptr<int32_t>(); p.dst_pos_ids = c.pos_ids_ptr; p.live_pos_ids = static_cast<int32_t>(pos_numel); p.cap_pos_ids = c.cap_pos_ids; }
    if (c.has_hiddens) { p.src_hiddens = input_hiddens.data_ptr(); p.dst_hiddens = c.hiddens_ptr; p.live_hiddens_bytes = static_cast<int64_t>(input_hiddens.nbytes()); p.cap_hiddens_bytes = c.cap_hiddens_bytes; }
    bindCommonKernelTargets(c, p, 1);
    return true;
}
#endif

}  // namespace

const CaptureMemoryHold* CudaGraphRunner::lookupReadyGraphHold(int64_t k) const {
    auto it = graph_instances_.find(k);
    return (it != graph_instances_.end() && it->second.is_captured_ && !needsHostMirrorsForKey(k)) ? &it->second.mem_hold_ : nullptr;
}

void CudaGraphRunner::initDirectContinuation(CaptureMemoryHold& mh) const {
    mh.direct_continuation_ready_ = false;
    mh.direct_fmha_seq_lens_buffers_.clear(); mh.direct_rope_seq_lens_buffers_.clear(); mh.direct_fmha_kv_offset_buffers_.clear();
    mh.direct_step0_cache_ = {};
    if (is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || !py_after_replay_method_.is_none() || !mh.attn_pyobj_ || mh.attn_pyobj_.is_none()) return;
    const auto& seq_p1 = mh.py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device;
    const int64_t cap_bs = mh.py_model_inputs_.input_ids.defined() ? mh.py_model_inputs_.input_ids.numel() : 0;
    if (cap_bs <= 0 || !seq_p1.defined() || !isValidI32Vec(seq_p1, cap_bs, seq_p1.device())) return;
    try {
        py::gil_scoped_acquire gil; std::vector<DirectImplEntry> entries;
        if (!extractDirectImplEntries(mh, entries, [&](const PyAttentionInputs& t) {
                return t.sequence_lengths_plus_1_device.defined() && t.sequence_lengths_plus_1_device.data_ptr() == seq_p1.data_ptr()
                       && t.sequence_lengths_plus_1_device.numel() >= cap_bs;
            })) return;
        const auto dev = seq_p1.device();
        std::vector<at::Tensor> fb, rb, kb; std::vector<CaptureMemoryHold::DirectStep0SeqTarget> seq_t;
        std::vector<CaptureMemoryHold::DirectStep0KvOffsetTarget> kv_t; std::vector<std::pair<std::string, const int32_t*>> kv_refs;
        bool step0_ok = !mh.requires_host_mirrors_ && engram_window_size_ == 0;
        if (!collectDirectSpecs(entries, cap_bs, true, false, position_id_len_factor_, dev, nullptr, fb, rb, kb, seq_t, kv_t, &kv_refs, step0_ok)) return;
        mh.direct_fmha_seq_lens_buffers_ = std::move(fb); mh.direct_rope_seq_lens_buffers_ = std::move(rb);
        mh.direct_fmha_kv_offset_buffers_ = std::move(kb); mh.direct_continuation_ready_ = !mh.direct_fmha_seq_lens_buffers_.empty();
#if USING_CUDA
        if (mh.direct_continuation_ready_ && step0_ok) {
            const auto& pmi = mh.py_model_inputs_; CaptureMemoryHold::DirectCommonCache s0;
            bool ok = mh.lm_head_logits_.defined() && cap_bs <= INT32_MAX && dev.is_cuda()
                      && isValidI32Vec(pmi.input_ids, cap_bs, dev) && isValidI32Vec(seq_p1, cap_bs, dev)
                      && isValidI32Vec(pmi.attention_inputs.decode_cu_seqlens_device, cap_bs + 1, dev)
                      && seq_t.size() <= (size_t)kMaxDirectDecodeStep0SeqTargets && kv_t.size() <= (size_t)kMaxDirectDecodeStep0SeqTargets
                      && populateCommonMeta(mh, cap_bs, cap_bs, position_id_len_factor_, kv_cache_group_tags_, dev, true, true, s0);
            for (size_t j = 0; ok && j < kv_t.size(); ++j) {
                int32_t bi = findBtIdx(s0.block_tables, kv_refs[j].first);
                ok = bi >= 0 && kv_refs[j].second == s0.block_tables[bi].ptr && kv_t[j].cols == s0.block_tables[bi].cols;
                if (ok) kv_t[j].block_table_idx = bi;
            }
            if (ok) {
                s0.captured_bs = (int32_t)cap_bs; s0.device = dev;
                s0.input_ids_ptr = pmi.input_ids.data_ptr<int32_t>(); s0.cap_input_ids = (int32_t)pmi.input_ids.numel();
                s0.seq_plus_1_ptr = seq_p1.data_ptr<int32_t>(); s0.cap_seq_plus_1 = (int32_t)seq_p1.numel();
                s0.seq_targets = std::move(seq_t); s0.kv_offset_targets = std::move(kv_t); s0.ready = true;
                mh.direct_step0_cache_ = std::move(s0);
            }
        }
#else
        (void)step0_ok; (void)seq_t; (void)kv_t; (void)kv_refs;
#endif
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("Failed to init direct decode continuation: %s", e.what());
        mh.direct_continuation_ready_ = false;
        mh.direct_fmha_seq_lens_buffers_.clear(); mh.direct_rope_seq_lens_buffers_.clear(); mh.direct_fmha_kv_offset_buffers_.clear();
        mh.direct_step0_cache_ = {};
    }
}

void CudaGraphRunner::initDirectMultiToken(CaptureMemoryHold& mh) const {
    mh.direct_multi_token_cache_ = {};
    if (!is_target_verify_ && !isMtpDraftPrefillCudaGraph()) return;
    mh.direct_fmha_kv_offset_buffers_.clear();
#if USING_CUDA
    const bool is_draft = isMtpDraftPrefillCudaGraph(), expect_lr = !is_draft && linear_replay_group_count_ > 0;
    const auto& pmi = mh.py_model_inputs_;
    const auto& ai  = pmi.attention_inputs;
    const auto &pfx = ai.prefix_lengths_device, &in_l = ai.input_lengths_device, &cu_s = ai.cu_seqlens_device,
               &cu_kv = ai.cu_kv_seqlens_device, &seq_p1 = ai.sequence_lengths_plus_1_device;
    if (isGenerationPrefillCudaGraph() || isEmbeddingStylePrefillCudaGraph() || mh.requires_host_mirrors_ || engram_window_size_ > 0
        || ai.linear_replay.has_value() != expect_lr || !py_after_replay_method_.is_none() || !mh.attn_pyobj_
        || mh.attn_pyobj_.is_none() || num_tokens_per_bs_ <= 0 || (is_draft && num_tokens_per_bs_ >= 16) || !pfx.defined() || !pfx.is_cuda()) return;
    const auto dev = pfx.device(); const int64_t cap_bs = in_l.defined() ? in_l.numel() : 0, cap_tok = pmi.input_ids.defined() ? pmi.input_ids.numel() : 0;
    const bool has_lm_idx = is_draft && capture_in_graph_lm_head_ && in_graph_select_lm_output_;
    if (!dev.is_cuda() || cap_bs <= 0 || cap_bs > INT32_MAX || cap_tok <= 0 || cap_tok > cap_bs * num_tokens_per_bs_
        || !isValidI32Vec(in_l, cap_bs, dev) || !isValidI32Vec(pfx, cap_bs, dev) || !isValidI32Vec(cu_s, cap_bs + 1, dev)
        || !isValidI32Vec(cu_kv, cap_bs + 1, dev) || !isValidI32Vec(pmi.input_ids, cap_tok, dev)
        || (!is_draft && (cap_tok != cap_bs * num_tokens_per_bs_ || !isValidI32Vec(seq_p1, cap_bs, dev)))
        || !isValid2DCuda(mh.decoder_layer_hidden_states_, cap_tok, dev)
        || (mh.mtp_target_hidden_states_.defined() && !isValid2DCuda(mh.mtp_target_hidden_states_, cap_tok, dev))
        || !isValid2DCuda(mh.lm_head_logits_, has_lm_idx ? cap_bs : cap_tok, dev)
        || (has_lm_idx && (!isValidI32Vec(pmi.lm_output_indexes, cap_bs, dev)
                           || (mh.lm_head_selected_hidden_.defined() && !isValid2DCuda(mh.lm_head_selected_hidden_, cap_bs, dev))))) return;
    try {
        py::gil_scoped_acquire gil; std::vector<DirectImplEntry> entries;
        if (!extractDirectImplEntries(mh, entries, [&](const PyAttentionInputs& t) {
                auto eq = [](const at::Tensor& a, const at::Tensor& b) { return a.defined() && b.defined() && a.data_ptr() == b.data_ptr(); };
                if (!eq(t.prefix_lengths_device, pfx) || !eq(t.input_lengths_device, in_l) || !eq(t.cu_seqlens_device, cu_s)
                    || !eq(t.cu_kv_seqlens_device, cu_kv) || (!is_draft && !eq(t.sequence_lengths_plus_1_device, seq_p1))
                    || t.linear_replay.has_value() != expect_lr) return false;
                if (expect_lr) {
                    const auto bt = ai.linear_replay->tensors(), tt = t.linear_replay->tensors();
                    for (size_t i = 0; i < bt.size(); ++i) if (!eq(*bt[i], *tt[i])) return false;
                }
                return true;
            })) return;
        CaptureMemoryHold::DirectMultiTokenCache c;
        c.is_draft_extend = is_draft; c.captured_bs = (int32_t)cap_bs; c.tokens_per_bs = num_tokens_per_bs_;
        c.cap_tokens = (int32_t)cap_tok; c.device = dev;
        c.input_ids_ptr = pmi.input_ids.data_ptr<int32_t>(); c.cap_input_ids = (int32_t)pmi.input_ids.numel();
        c.prefix_lengths_ptr = pfx.data_ptr<int32_t>(); c.input_lengths_ptr = in_l.data_ptr<int32_t>();
        c.cu_seqlens_ptr = cu_s.data_ptr<int32_t>(); c.cu_kv_seqlens_ptr = cu_kv.data_ptr<int32_t>();
        if (!is_draft) { c.seq_plus_1_ptr = seq_p1.data_ptr<int32_t>(); c.cap_seq_plus_1 = (int32_t)seq_p1.numel(); }
        if (expect_lr) {
            const auto& lr = *ai.linear_replay;
            if (!validateLinearReplayTensors(lr, linear_replay_group_count_, cap_bs, dev)) return;
            c.has_linear_replay = true; c.linear_replay_groups = linear_replay_group_count_;
            c.lr_slot_ids_ptr = lr.slot_ids.data_ptr<int32_t>(); c.lr_prev_accept_lengths_ptr = lr.prev_accept_lengths.data_ptr<int32_t>();
            c.lr_history_valid_lengths_ptr = lr.history_valid_lengths.data_ptr<int32_t>(); c.lr_history_log_banks_ptr = lr.history_log_banks.data_ptr<int32_t>();
            c.lr_init_kinds_ptr = lr.init_kinds.data_ptr<int32_t>(); c.lr_anchor_processed_lengths_ptr = lr.anchor_processed_lengths.data_ptr<int32_t>();
            c.lr_active_block_ids_ptr = lr.active_block_ids.data_ptr<int32_t>(); c.lr_active_dst_row_stride = (int32_t)lr.active_block_ids.stride(0);
            c.lr_state_read_block_ids_ptr = lr.state_read_block_ids.data_ptr<int32_t>(); c.lr_state_read_dst_row_stride = (int32_t)lr.state_read_block_ids.stride(0);
        }
        if (has_lm_idx) { c.has_lm_output_indexes = true; c.lm_output_indexes_ptr = pmi.lm_output_indexes.data_ptr<int32_t>(); c.cap_lm_output_indexes = (int32_t)pmi.lm_output_indexes.numel(); }
        if (!populateCommonMeta(mh, cap_bs, cap_tok, position_id_len_factor_, kv_cache_group_tags_, dev, is_draft, true, c)) return;
        std::vector<at::Tensor> fb, rb, kb; bool exact_ok = true;
        if (!collectDirectSpecs(entries, cap_bs, false, is_draft, position_id_len_factor_, dev, &c.block_tables, fb, rb, kb, c.seq_targets, c.kv_offset_targets, nullptr, exact_ok)
            || !exact_ok || c.seq_targets.empty() || c.seq_targets.size() > (size_t)kMaxDirectDecodeStep0SeqTargets || c.kv_offset_targets.size() > (size_t)kMaxDirectDecodeStep0SeqTargets) return;
        c.ready = true; mh.direct_fmha_seq_lens_buffers_ = std::move(fb); mh.direct_fmha_kv_offset_buffers_ = std::move(kb); mh.direct_multi_token_cache_ = std::move(c);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("Failed to init direct multi-token cache: %s", e.what());
        mh.direct_fmha_seq_lens_buffers_.clear(); mh.direct_fmha_kv_offset_buffers_.clear(); mh.direct_multi_token_cache_ = {};
    }
#endif
}

bool CudaGraphRunner::needsHostMirrorsForKey(int64_t k) const {
    auto it = graph_instances_.find(k);
    if (it == graph_instances_.end()) return true;
    return it->second.mem_hold_.requires_host_mirrors_ || !py_after_replay_method_.is_none()
           || isGenerationPrefillCudaGraph() || isEmbeddingStylePrefillCudaGraph() || engram_window_size_ > 0;
}

void CudaGraphRunner::invalidateDecodeContinuation() { decode_continuation_ = {}; }

void CudaGraphRunner::armDecodeContinuation(const CudaGraphState& s, bool has_hiddens, const torch::Tensor& raw_bt) {
    const int64_t k = getGraphKey(s);
    if (is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1 || s.current_batch_size <= 0
        || prepared_attention_inputs_.load(std::memory_order_acquire) || !lookupReadyGraphHold(k)) { invalidateDecodeContinuation(); return; }
    decode_continuation_ = {true, has_hiddens, k, s.current_batch_size, raw_bt};
}

bool CudaGraphRunner::canDoDirectReplayBase() const {
    return enable_cuda_graph_ && engram_window_size_ == 0 && py_after_replay_method_.is_none() && !capture_range_.empty();
}

bool CudaGraphRunner::supportsDirectReplay(size_t bs, size_t tpb) const {
#if !USING_CUDA
    return false;
#else
    if (!canDoDirectReplayBase() || !bs || !tpb) return false;
    if (is_target_verify_ && !is_prefill_cuda_graph_mode_) return hasDirectMultiTokenReady(static_cast<int>(bs), static_cast<int>(tpb), false);
    if (isMtpDraftPrefillCudaGraph()) return hasDirectMultiTokenReady(static_cast<int>(bs), static_cast<int>(tpb), true);
    int rbs = 0; int64_t key = 0;
    if (!is_target_verify_ && !is_prefill_cuda_graph_mode_ && num_tokens_per_bs_ == 1 && tpb == 1 && selectGraphKeyByMinCap(bs, rbs, key)) {
        const auto* mh = lookupReadyGraphHold(key);
        return mh && mh->direct_continuation_ready_ && mh->direct_step0_cache_.ready && mh->direct_step0_cache_.captured_bs == rbs;
    }
    return false;
#endif
}

bool CudaGraphRunner::tryForwardDirectContinuation(const DirectGraphForwardRequest& req, PyModelOutputs& out) {
    c10::InferenceMode ig(true); RTP_LLM_PROFILE_SCOPE("cuda_graph.tryForwardDirectContinuation"); out = {};
    const bool live_hid = req.input_hiddens.defined() && req.input_hiddens.numel() > 0;
    const auto& exp_bt = decode_continuation_.kv_cache_kernel_block_id;
    const bool bt_ok = req.raw_block_table_tensor.defined() && exp_bt.defined() && req.raw_block_table_tensor.data_ptr() == exp_bt.data_ptr()
                       && req.raw_block_table_tensor.sizes() == exp_bt.sizes() && req.raw_block_table_tensor.strides() == exp_bt.strides();
    if (!decode_continuation_.valid || !lookupReadyGraphHold(decode_continuation_.graph_key) || prepared_attention_inputs_.load(std::memory_order_acquire)
        || req.tokens_per_bs != 1 || req.batch_size <= 0 || req.batch_size != decode_continuation_.batch_size
        || live_hid != decode_continuation_.has_input_hiddens || !bt_ok) { invalidateDecodeContinuation(); return false; }
    const int64_t key = decode_continuation_.graph_key;
    auto& mh = graph_instances_.at(key).mem_hold_;
    auto& pmi = mh.py_model_inputs_;
    const int bs = req.batch_size;
    if (bs > pmi.input_ids.numel() || !isValidI32Vec(req.token_ids, bs, pmi.input_ids.device(), true)
        || !isValidI32Vec(req.sequence_lengths, bs, pmi.input_ids.device(), true)
        || (live_hid && (!isValid2DCuda(req.input_hiddens, bs, pmi.input_ids.device()) || !req.input_hiddens.is_contiguous() || req.input_hiddens.size(0) != bs
                         || !isValid2DCuda(pmi.input_hiddens, bs, pmi.input_ids.device()) || req.input_hiddens.size(1) != pmi.input_hiddens.size(1)
                         || req.input_hiddens.dtype() != pmi.input_hiddens.dtype()))
        || !isValidI32Vec(pmi.attention_inputs.sequence_lengths_plus_1_device, bs, pmi.input_ids.device())) { invalidateDecodeContinuation(); return false; }
    size_t pos_numel = 0;
    if (position_id_len_factor_ > 0 && (!validateComboPositionIdsForReplay(position_id_len_factor_, bs, req.combo_position_ids, pmi.combo_position_ids, pos_numel)
                                        || (size_t)req.combo_position_ids.numel() != pos_numel)) { invalidateDecodeContinuation(); return false; }
    FusedD2DCopyParams d2d;
    d2d.add(req.token_ids.data_ptr(), pmi.input_ids.data_ptr(), (size_t)bs * sizeof(int32_t));
    if (live_hid) d2d.add(req.input_hiddens.data_ptr(), pmi.input_hiddens.data_ptr(), req.input_hiddens.nbytes());
    if (position_id_len_factor_ > 0) d2d.add(req.combo_position_ids.data_ptr(), pmi.combo_position_ids.data_ptr(), pos_numel * req.combo_position_ids.element_size());
    auto copy_bufs = [&](FusedD2DCopyParams& p, const void* src, const std::vector<at::Tensor>& bufs) {
        for (const auto& b : bufs) { if (p.num_copies >= MAX_FUSED_D2D_COPIES) { fusedCopy(p); p.clear(); } p.add(src, b.data_ptr(), (size_t)bs * sizeof(int32_t)); }
    };
    if (mh.direct_continuation_ready_) copy_bufs(d2d, req.sequence_lengths.data_ptr(), mh.direct_rope_seq_lens_buffers_);
    fusedCopy(d2d);
    auto dst_p1 = pmi.attention_inputs.sequence_lengths_plus_1_device.narrow(0, 0, bs);
    at::add_out(dst_p1, req.sequence_lengths, 1);
    if (mh.direct_continuation_ready_) { FusedD2DCopyParams fc; copy_bufs(fc, dst_p1.data_ptr(), mh.direct_fmha_seq_lens_buffers_); if (fc.num_copies > 0) fusedCopy(fc); }
    else { py::gil_scoped_acquire gil; cuda_graph_internal::callPrepareCudaGraph(mh.attn_pyobj_, pmi); }
    replayGraph(key); forward_event_.record(cuda_graph::graphGetCurrentStream()); populateCapturedOutputs(mh, bs, bs, out);
    return true;
}

bool CudaGraphRunner::selectGraphKeyByMinCap(int64_t min_cap, int& out_cap, int64_t& out_key) const {
    if (min_cap <= 0 || min_cap > INT32_MAX || capture_range_.empty()) return false;
    auto it = std::lower_bound(capture_range_.begin(), capture_range_.end(), static_cast<int>(min_cap));
    if (it == capture_range_.end()) return false;
    out_cap = *it; out_key = static_cast<int64_t>(out_cap); return true;
}

bool CudaGraphRunner::hasDirectMultiTokenReady(int bs, int tpb, bool is_draft) const {
#if !USING_CUDA
    return false;
#else
    if (!canDoDirectReplayBase() || tpb <= 0 || num_tokens_per_bs_ != tpb || bs <= 0) return false;
    int rbs = 0; int64_t key = 0;
    const bool ok = is_draft ? (isMtpDraftPrefillCudaGraph() && !isGenerationPrefillCudaGraph() && !isEmbeddingStylePrefillCudaGraph()
                                && capture_in_graph_lm_head_ && in_graph_select_lm_output_ && selectGraphKeyByMinCap((int64_t)bs * tpb, rbs, key))
                             : (!is_prefill_cuda_graph_mode_ && is_target_verify_ && selectGraphKeyByMinCap(bs, rbs, key));
    const auto* mh = ok ? lookupReadyGraphHold(key) : nullptr;
    if (!mh) return false;
    const auto& c = mh->direct_multi_token_cache_;
    if (!c.ready || c.is_draft_extend != is_draft || c.tokens_per_bs != tpb) return false;
    if (is_draft) return c.has_lm_output_indexes && bs <= c.captured_bs && (int64_t)bs * tpb <= c.cap_input_ids;
    const bool exp_lr = linear_replay_group_count_ > 0;
    return c.captured_bs == rbs && c.has_linear_replay == exp_lr && (!exp_lr || c.linear_replay_groups == linear_replay_group_count_);
#endif
}

void CudaGraphRunner::captureMultiStepDraftGraphs(const std::vector<int>& k_steps_list) {
#if !USING_CUDA
    (void)k_steps_list;
#else
    if (!canDoDirectReplayBase() || is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || !capture_in_graph_lm_head_ || !py_forward_multi_step_draft_ || py_forward_multi_step_draft_.is_none()) return;
    std::vector<int> uk = k_steps_list; std::sort(uk.begin(), uk.end()); uk.erase(std::unique(uk.begin(), uk.end()), uk.end());
    if (uk.empty()) return;
    py::gil_scoped_acquire gil; c10::InferenceMode ig(true);
    auto collectives = py::module_::import("rtp_llm.models_py.distributed.all_reduce");
    for (int i = (int)capture_range_.size() - 1; i >= 0; --i) {
        const int bs = capture_range_[i]; const int64_t bk = bs;
        if (!lookupReadyGraphHold(bk)) continue;
        auto& mh = graph_instances_.at(bk).mem_hold_; const auto& c = mh.direct_step0_cache_;
        if (!mh.direct_continuation_ready_ || !c.ready || !c.has_hiddens || c.captured_bs != bs || !mh.lm_head_logits_.defined()) continue;
        auto& in = mh.py_model_inputs_;
        auto reset_step0 = [&]() {
            if (in.input_ids.defined() && in.input_ids.numel() > 0) in.input_ids.zero_();
            if (in.input_hiddens.defined() && in.input_hiddens.numel() > 0) in.input_hiddens.zero_();
            if (position_id_len_factor_ > 0 && in.combo_position_ids.defined() && in.combo_position_ids.numel() > 0) in.combo_position_ids.zero_();
            in.attention_inputs.sequence_lengths_plus_1_device.fill_(1);
            for (auto& b : mh.direct_fmha_seq_lens_buffers_) b.fill_(1);
            for (auto& b : mh.direct_rope_seq_lens_buffers_) b.zero_();
        };
        py::cpp_function adv([&]() {
            auto sp1 = in.attention_inputs.sequence_lengths_plus_1_device;
            auto pos = (position_id_len_factor_ > 0 && in.combo_position_ids.defined()) ? in.combo_position_ids : torch::Tensor();
            cuda_graph_direct_kernels::invokeAdvanceDraftInput(sp1, pos, sp1, pos);
            for (size_t k = 0; k < std::max(mh.direct_fmha_seq_lens_buffers_.size(), mh.direct_rope_seq_lens_buffers_.size()); ++k) {
                auto f = k < mh.direct_fmha_seq_lens_buffers_.size() ? mh.direct_fmha_seq_lens_buffers_[k] : torch::Tensor();
                auto r = k < mh.direct_rope_seq_lens_buffers_.size() ? mh.direct_rope_seq_lens_buffers_[k] : torch::Tensor();
                torch::Tensor empty_r;
                auto& seq_out = f.defined() ? f : r;
                auto& pos_out = f.defined() ? r : empty_r;
                cuda_graph_direct_kernels::invokeAdvanceDraftInput(seq_out, pos_out, seq_out, pos_out);
            }
        });
        for (int ks : uk) {
            if (ks < 1 || max_seq_len_ < ks + 1) continue;
            const auto mk = std::make_pair(bk, ks);
            if (multi_step_draft_graphs_.count(mk) && multi_step_draft_graphs_[mk].is_captured_) continue;
            auto& inst = multi_step_draft_graphs_[mk]; inst.real_graph_bs_ = bs; inst.k_steps_ = ks; inst.is_captured_ = false;
            inst.out_tokens_ = torch::zeros({ks, bs}, torch::TensorOptions().dtype(torch::kInt32).device(c.device));
            if (!inst.graph_instance_) inst.graph_instance_ = std::make_unique<GraphInstance>(enable_cuda_graph_debug_mode_);
            auto run = [&]() { py_forward_multi_step_draft_(in, mh.attn_pyobj_, ks, inst.out_tokens_, adv, py::arg("step_logits_buf") = py::cast(mh.lm_head_logits_), py::arg("emit_bf16") = in_graph_emit_bf16_logits_, py::arg("use_distributed_argmax") = in_graph_use_distributed_argmax_); };
            { ScopedEnvFlag cg("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", "1"); ScopedCudaGraphWarmupForwardFlag fp; for (int w = 0; w < 2; ++w) { reset_step0(); run(); } }
            reset_step0(); cuda_graph::graphDeviceSynchronize();
            {
                CudaGraphStreamLife sl(capture_stream_); auto& g = inst.graph_instance_->graph_;
                if (enable_cuda_graph_debug_mode_) g.enable_debug_mode();
                collectives.attr("begin_graph_capture")();
                try {
                    capture_session_may_be_dirty_.store(true, std::memory_order_release);
                    cuda_graph::graphCaptureBegin(g, shared_graph_pool_);
                    cuda_graph::GraphNcclCaptureContext ctx; CudaGraphCaptureGuard cg(&ctx);
                    run(); g.capture_end(); collectives.attr("end_graph_capture")();
                } catch (...) { collectives.attr("abort_graph_capture")(); throw; }
                cuda_graph::finish_capture_session();
            }
            reset_step0();
            const bool keep_raw = shouldKeepRawCudaGraph();
            if (!keep_raw) cuda_graph::graphUpload(inst.graph_instance_->graph_, cuda_graph::graphGetCurrentStream());
            inst.graph_instance_->graph_.replay();
            if (keep_raw) cuda_graph::graphUpload(inst.graph_instance_->graph_, cuda_graph::graphGetCurrentStream());
            cuda_graph::graphDeviceSynchronize(); reset_step0();
            inst.is_captured_ = inst.graph_instance_->is_captured_ = true; capture_session_may_be_dirty_.store(false, std::memory_order_release);
        }
    }
#endif
}

bool CudaGraphRunner::tryForwardMultiStepDraft(const DirectGraphForwardRequest& req, int k_steps, torch::Tensor& out_tokens) {
    invalidateDecodeContinuation();
#if !USING_CUDA
    return false;
#else
    int rbs = 0; int64_t key = 0;
    if (!canDoDirectReplayBase() || is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || prepared_attention_inputs_.load(std::memory_order_acquire) || k_steps < 1 || max_seq_len_ < k_steps + 1
        || req.batch_size <= 0 || req.tokens_per_bs != 1 || !selectGraphKeyByMinCap(req.batch_size, rbs, key)) return false;
    const auto* mh = lookupReadyGraphHold(key); auto mi = multi_step_draft_graphs_.find(std::make_pair(key, k_steps));
    if (!mh || mi == multi_step_draft_graphs_.end() || !mi->second.is_captured_ || !mh->direct_continuation_ready_
        || !mh->direct_step0_cache_.ready || mh->direct_step0_cache_.captured_bs != rbs) return false;
    DirectDecodeStep0GraphInputsParams kp;
    if (!buildDirectDecodeStep0KernelParams(req.batch_size, position_id_len_factor_, *mh, req.token_ids, req.input_hiddens,
                                            req.combo_position_ids, req.sequence_lengths, req.block_tables_by_tag, true, kp)) return false;
    c10::InferenceMode ig(true); RTP_LLM_PROFILE_SCOPE("cuda_graph.tryForwardMultiStepDraft"); out_tokens.reset();
    cuda_graph_direct_kernels::invokePrepareDecodeStep0GraphInputs(kp, mh->direct_step0_cache_.device);
    mi->second.graph_instance_->graph_.replay(); forward_event_.record(cuda_graph::graphGetCurrentStream());
    out_tokens = mi->second.out_tokens_.narrow(1, 0, req.batch_size); return true;
#endif
}

bool CudaGraphRunner::tryForwardDirectMultiToken(const DirectGraphForwardRequest& req, bool is_draft_extend, PyModelOutputs& out) {
#if !USING_CUDA
    return false;
#else
    if (!hasDirectMultiTokenReady(req.batch_size, req.tokens_per_bs, is_draft_extend)) return false;
    const bool is_draft = is_draft_extend;
    if (is_draft && req.is_draft_extend && req.linear_replay) return false;
    int rbs = 0; int64_t key = 0;
    selectGraphKeyByMinCap(is_draft ? (int64_t)req.batch_size * req.tokens_per_bs : req.batch_size, rbs, key);
    const auto* mh = lookupReadyGraphHold(key); if (!mh) return false;
    const auto& c = mh->direct_multi_token_cache_; const int64_t lt = (int64_t)req.batch_size * req.tokens_per_bs;
    if (!isValidI32Vec(req.token_ids, lt, c.device, true) || !isValidI32Vec(req.prefix_lengths, req.batch_size, c.device, true)) return false;
    const int32_t* spfx = req.prefix_lengths.data_ptr<int32_t>();
    if (spfx == c.prefix_lengths_ptr) return false;
    DirectMultiTokenGraphInputsParams p;
    if (is_draft) {
        if (req.batch_size > c.cap_lm_output_indexes || !isValidI32Vec(req.lm_output_indexes, req.batch_size, c.device, true)
            || !validateDirectHiddensReplayInput(req.input_hiddens, lt, c) || req.lm_output_indexes.data_ptr<int32_t>() == c.lm_output_indexes_ptr) return false;
        p.src_lm_output_indexes = req.lm_output_indexes.data_ptr<int32_t>(); p.dst_lm_output_indexes = c.lm_output_indexes_ptr; p.cap_lm_output_indexes = c.cap_lm_output_indexes;
        if (c.has_hiddens) { p.src_hiddens = req.input_hiddens.data_ptr(); p.live_hiddens_bytes = (int64_t)req.input_hiddens.nbytes(); }
        p.dst_hiddens = c.hiddens_ptr; p.cap_hiddens_bytes = c.cap_hiddens_bytes;
    } else {
        if (c.has_hiddens || req.linear_replay.has_value() != c.has_linear_replay) return false;
        if (req.sequence_lengths_plus_1.defined() && req.sequence_lengths_plus_1.numel() > 0) {
            if (!isValidI32Vec(req.sequence_lengths_plus_1, req.batch_size, c.device, true) || req.sequence_lengths_plus_1.data_ptr<int32_t>() == c.seq_plus_1_ptr) return false;
            p.src_seq_plus_1 = req.sequence_lengths_plus_1.data_ptr<int32_t>();
        }
        if (c.has_linear_replay) {
            const auto& lr = *req.linear_replay;
            const int32_t* dsts[] = {c.lr_slot_ids_ptr, c.lr_active_block_ids_ptr, c.lr_prev_accept_lengths_ptr, c.lr_history_valid_lengths_ptr,
                                     c.lr_history_log_banks_ptr, c.lr_init_kinds_ptr, c.lr_state_read_block_ids_ptr, c.lr_anchor_processed_lengths_ptr};
            if (c.linear_replay_groups <= 0 || !validateLinearReplayTensors(lr, c.linear_replay_groups, req.batch_size, c.device, dsts)) return false;
            p.has_linear_replay = 1; p.linear_replay_groups = c.linear_replay_groups;
            p.src_lr_slot_ids = lr.slot_ids.data_ptr<int32_t>(); p.dst_lr_slot_ids = c.lr_slot_ids_ptr;
            p.src_lr_prev_accept_lengths = lr.prev_accept_lengths.data_ptr<int32_t>(); p.dst_lr_prev_accept_lengths = c.lr_prev_accept_lengths_ptr;
            p.src_lr_history_valid_lengths = lr.history_valid_lengths.data_ptr<int32_t>(); p.dst_lr_history_valid_lengths = c.lr_history_valid_lengths_ptr;
            p.src_lr_history_log_banks = lr.history_log_banks.data_ptr<int32_t>(); p.dst_lr_history_log_banks = c.lr_history_log_banks_ptr;
            p.src_lr_init_kinds = lr.init_kinds.data_ptr<int32_t>(); p.dst_lr_init_kinds = c.lr_init_kinds_ptr;
            p.src_lr_anchor_processed_lengths = lr.anchor_processed_lengths.data_ptr<int32_t>(); p.dst_lr_anchor_processed_lengths = c.lr_anchor_processed_lengths_ptr;
            p.src_lr_active_block_ids = lr.active_block_ids.data_ptr<int32_t>(); p.dst_lr_active_block_ids = c.lr_active_block_ids_ptr;
            p.src_lr_active_row_stride = (int32_t)lr.active_block_ids.stride(0); p.dst_lr_active_row_stride = c.lr_active_dst_row_stride;
            p.src_lr_state_read_block_ids = lr.state_read_block_ids.data_ptr<int32_t>(); p.dst_lr_state_read_block_ids = c.lr_state_read_block_ids_ptr;
            p.src_lr_state_read_row_stride = (int32_t)lr.state_read_block_ids.stride(0); p.dst_lr_state_read_row_stride = c.lr_state_read_dst_row_stride;
        }
    }
    size_t pos_numel = 0;
    if (!validateComboPosAndTargets(position_id_len_factor_, (int)lt, req.combo_position_ids, *mh, c, spfx, c.captured_bs, pos_numel)
        || !validateAndBindDirectBlockTables(req.batch_size, c, req.block_tables_by_tag, p.block_tables)) return false;
    p.batch_size = req.batch_size; p.tokens_per_bs = req.tokens_per_bs; p.cap_bs = c.captured_bs; p.is_draft_extend = is_draft_extend;
    p.src_tokens = req.token_ids.data_ptr<int32_t>(); p.dst_input_ids = c.input_ids_ptr; p.cap_input_ids = c.cap_input_ids;
    p.src_prefix_lengths = spfx; p.dst_prefix_lengths = c.prefix_lengths_ptr; p.dst_input_lengths = c.input_lengths_ptr;
    p.dst_cu_seqlens = c.cu_seqlens_ptr; p.dst_cu_kv_seqlens = c.cu_kv_seqlens_ptr; p.dst_seq_plus_1 = c.seq_plus_1_ptr;
    if (position_id_len_factor_ > 0 && c.pos_ids_ptr) { p.src_pos_ids = req.combo_position_ids.data_ptr<int32_t>(); p.dst_pos_ids = c.pos_ids_ptr; p.live_pos_ids = (int32_t)pos_numel; p.cap_pos_ids = c.cap_pos_ids; }
    bindCommonKernelTargets(c, p, 0);
    c10::InferenceMode ig(true); RTP_LLM_PROFILE_SCOPE(is_draft_extend ? "cuda_graph.tryForwardDirect(draft_prefill)" : "cuda_graph.tryForwardDirect(target_verify)");
    cuda_graph_direct_kernels::invokePrepareMultiTokenGraphInputs(p, c.device);
    replayGraph(key); forward_event_.record(cuda_graph::graphGetCurrentStream()); populateCapturedOutputs(*mh, lt, is_draft_extend ? req.batch_size : lt, out); return true;
#endif
}

bool CudaGraphRunner::tryForwardDirect(const DirectGraphForwardRequest& req, PyModelOutputs& out) {
    invalidateDecodeContinuation();
#if !USING_CUDA
    return false;
#else
    if (!canDoDirectReplayBase() || prepared_attention_inputs_.load(std::memory_order_acquire) || req.batch_size <= 0 || req.tokens_per_bs <= 0) return false;
    if (!is_prefill_cuda_graph_mode_ && !is_target_verify_ && num_tokens_per_bs_ == 1) {
        int rbs = 0; int64_t key = 0; if (req.tokens_per_bs != 1 || !selectGraphKeyByMinCap(req.batch_size, rbs, key)) return false;
        const auto* mh = lookupReadyGraphHold(key);
        if (!mh || !mh->direct_continuation_ready_ || !mh->direct_step0_cache_.ready || mh->direct_step0_cache_.captured_bs != rbs) return false;
        DirectDecodeStep0GraphInputsParams kp;
        if (!buildDirectDecodeStep0KernelParams(req.batch_size, position_id_len_factor_, *mh, req.token_ids, req.input_hiddens, req.combo_position_ids, req.sequence_lengths, req.block_tables_by_tag, false, kp)) return false;
        c10::InferenceMode ig(true); RTP_LLM_PROFILE_SCOPE("cuda_graph.tryForwardDirect(decode_step0)");
        cuda_graph_direct_kernels::invokePrepareDecodeStep0GraphInputs(kp, mh->direct_step0_cache_.device);
        replayGraph(key); forward_event_.record(cuda_graph::graphGetCurrentStream()); populateCapturedOutputs(*mh, req.batch_size, req.batch_size, out);
        if (req.allow_arm_continuation) decode_continuation_ = {true, req.input_hiddens.defined() && req.input_hiddens.numel() > 0, key, req.batch_size, req.raw_block_table_tensor};
        return true;
    }
    return (is_target_verify_ && !is_prefill_cuda_graph_mode_) ? tryForwardDirectMultiToken(req, false, out)
                                                               : (isMtpDraftPrefillCudaGraph() && tryForwardDirectMultiToken(req, true, out));
#endif
}

}  // namespace rtp_llm
