#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cuda_graph/combo_position_ids_validation.h"
#include "rtp_llm/cpp/cuda_graph/prepared_attention_inputs_guard.h"
#include "rtp_llm/cpp/cuda_graph/generation_prefill_cuda_graph_replay_metadata.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <c10/core/InferenceMode.h>
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include "torch/csrc/autograd/generated/variable_factories.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#if USING_CUDA || USING_ROCM
#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_prepare.h"
#endif
#if USING_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#endif
using namespace torch_ext;
namespace rtp_llm {

namespace {
class ScopedCudaGraphWarmupForwardFlag {
public:
    ScopedCudaGraphWarmupForwardFlag() {
        pushCudaGraphWarmupForwardFlag();
    }
    ~ScopedCudaGraphWarmupForwardFlag() {
        popCudaGraphWarmupForwardFlag();
    }
};
int64_t expandedCaptureBlockTableWidth(const GroupBase& group, size_t physical) {
    const size_t expansion =
        group.policy.group_type == CacheGroupType::FULL ? std::max<size_t>(1, group.kernelBlocksPerKvBlock()) : 1;
    const size_t limit = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    RTP_LLM_CHECK_WITH_INFO(physical > 0 && physical <= limit / expansion, "CUDA graph block table capacity overflow");
    return static_cast<int64_t>(physical * expansion);
}
}  // namespace

int64_t CudaGraphRunner::captureKernelBlockTableWidth(const CacheTopology& topology,
                                                      size_t               max_seq_len,
                                                      size_t               max_reserved_step) {
    RTP_LLM_CHECK_WITH_INFO(!topology.groups().empty(), "CUDA graph requires a non-empty cache topology");
    const size_t limit = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    RTP_LLM_CHECK_WITH_INFO(max_seq_len > 0 && max_seq_len <= limit && max_reserved_step <= limit - max_seq_len,
                            "CUDA graph sequence/reserve size overflow");
    int64_t width = 0;
    for (const auto& group : topology.groups()) {
        const size_t span = group.seqSizePerBlock();
        RTP_LLM_CHECK_WITH_INFO(span > 0, "CUDA graph requires a positive group block span");
        const size_t tokens =
            group.policy.group_type == CacheGroupType::LINEAR ? max_seq_len : max_seq_len + max_reserved_step;
        size_t physical = tokens / span + (tokens % span != 0);
        if (group.policy.group_type == CacheGroupType::LINEAR && max_reserved_step > 0) {
            physical += max_reserved_step - 1;
        }
        width = std::max(width, expandedCaptureBlockTableWidth(group, physical));
    }
    return width;
}

int64_t CudaGraphRunner::captureKernelBlockTableWidth(const CacheTopology& topology, size_t fake_physical_block_count) {
    RTP_LLM_CHECK_WITH_INFO(!topology.groups().empty(), "CUDA graph requires a non-empty cache topology");
    int64_t width = 0;
    for (const auto& group : topology.groups()) {
        width = std::max(width, expandedCaptureBlockTableWidth(group, std::max<size_t>(1, fake_physical_block_count)));
    }
    return width;
}

std::vector<DecodeCaptureLengthBucket> CudaGraphRunner::computeDecodeCaptureBuckets(
    const CacheTopology&    topology,
    const std::vector<int>& configured_seq_len_buckets,
    size_t                  max_seq_len,
    size_t                  max_reserved_step,
    size_t                  fake_physical_block_count) {
    RTP_LLM_CHECK_WITH_INFO(!topology.groups().empty(), "CUDA graph requires a non-empty cache topology");
    RTP_LLM_CHECK_WITH_INFO(max_seq_len > 0 && max_seq_len <= static_cast<size_t>(std::numeric_limits<int>::max()),
                            "CUDA graph max sequence length %zu must be in [1, INT_MAX]",
                            max_seq_len);
    const int64_t full_real_width = captureKernelBlockTableWidth(topology, max_seq_len, max_reserved_step);
    const int64_t fake_width =
        fake_physical_block_count > 0 ? captureKernelBlockTableWidth(topology, fake_physical_block_count) : 0;
    const int64_t full_width = std::max(full_real_width, fake_width);

    std::vector<int> target_seq_lens;
    target_seq_lens.reserve(configured_seq_len_buckets.size() + 1);
    for (int seq_len : configured_seq_len_buckets) {
        RTP_LLM_CHECK_WITH_INFO(
            seq_len > 0, "DECODE_CAPTURE_SEQ_LEN_BUCKETS bucket must be positive, got %d", seq_len);
        if (static_cast<size_t>(seq_len) < max_seq_len) {
            target_seq_lens.push_back(seq_len);
        }
    }
    target_seq_lens.push_back(static_cast<int>(max_seq_len));
    std::sort(target_seq_lens.begin(), target_seq_lens.end());
    target_seq_lens.erase(std::unique(target_seq_lens.begin(), target_seq_lens.end()), target_seq_lens.end());

    bool has_full_group = false;
    for (const auto& group : topology.groups()) {
        if (group.policy.group_type == CacheGroupType::FULL) {
            has_full_group = true;
            break;
        }
    }

    std::vector<DecodeCaptureLengthBucket> buckets;
    buckets.reserve(target_seq_lens.size());
    for (int bucket_seq_len : target_seq_lens) {
        if (static_cast<size_t>(bucket_seq_len) >= max_seq_len) {
            buckets.push_back(DecodeCaptureLengthBucket{bucket_seq_len, full_width, full_width});
            continue;
        }
        const int64_t bucket_width = std::min(
            full_width,
            captureKernelBlockTableWidth(topology, static_cast<size_t>(bucket_seq_len), max_reserved_step));
        int64_t selection_width = std::numeric_limits<int64_t>::max();
        for (const auto& group : topology.groups()) {
            if (has_full_group && group.policy.group_type != CacheGroupType::FULL) {
                continue;
            }
            const size_t span = group.seqSizePerBlock();
            RTP_LLM_CHECK_WITH_INFO(span > 0, "CUDA graph requires a positive group block span");
            const size_t physical_floor = static_cast<size_t>(bucket_seq_len) / span;
            selection_width             = std::min(
                selection_width, physical_floor == 0 ? int64_t{0} : expandedCaptureBlockTableWidth(group, physical_floor));
        }
        if (selection_width == std::numeric_limits<int64_t>::max()) {
            selection_width = 0;
        }
        selection_width = std::min(selection_width, bucket_width);
        buckets.push_back(DecodeCaptureLengthBucket{bucket_seq_len, bucket_width, selection_width});
    }
    return buckets;
}

namespace {

struct FallbackTick {
    uint64_t count;
    bool     should_log;
};

FallbackTick tickFallback(std::atomic<uint64_t>& counter) {
    const uint64_t count = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    return {count, count != 0 && (count & (count - 1)) == 0};
}

class ScopedEnvFlag {
public:
    ScopedEnvFlag(const char* name, const char* value): name_(name) {
        // Python's os.environ is a cached mapping: changing the process
        // environment with setenv() does not update the mapping that
        // os.environ.get() reads.  The warmup signal is consumed by Python,
        // so update os.environ itself (which also calls putenv()) while the
        // GIL is held.  Otherwise the compiled SM120 MoE path is skipped
        // during warmup and torch.compile first runs inside graph capture.
        py::gil_scoped_acquire gil;
        auto                   environ = py::module_::import("os").attr("environ");
        auto                   py_name = py::str(name_);
        if (environ.contains(py_name)) {
            had_old_value_ = true;
            old_value_     = py::cast<std::string>(environ[py_name]);
        }
        environ[py_name] = py::str(value);
    }

    ~ScopedEnvFlag() noexcept {
        py::gil_scoped_acquire gil;
        try {
            auto environ = py::module_::import("os").attr("environ");
            auto py_name = py::str(name_);
            if (had_old_value_) {
                environ[py_name] = py::str(old_value_);
            } else {
                environ.attr("pop")(py_name, py::none());
            }
        } catch (py::error_already_set& error) {
            error.discard_as_unraisable("ScopedEnvFlag::~ScopedEnvFlag");
        }
    }

private:
    std::string name_;
    bool        had_old_value_ = false;
    std::string old_value_;
};

// The stream-async pipelines (RTP_LLM_STREAM_ASYNC / RTP_LLM_MTP_ASYNC_PREPARE
// all set to 1 on the reference deployment) run the syncing prepare on a
// dedicated worker (PyWrappedModel::prepareAttentionInputs with
// skip_forward_event_sync=false) and keep every replay-prep mutation
// stream-ordered, so skipping the forward-event wait there is safe. The
// default host pipeline mutates pinned capture buffers directly from the CPU
// (host memcpy / fill_params / fa2 replan staging), exactly like main, and
// therefore must wait for the previous replay before touching them — main did
// this unconditionally in prepareInputs().
bool streamAsyncReplayPrepEnabled() {
    static const bool enabled = []() {
        auto is_on = [](const char* name) {
            const char* value = std::getenv(name);
            return value != nullptr && std::string(value) == "1";
        };
        return is_on("RTP_LLM_STREAM_ASYNC") || is_on("RTP_LLM_MTP_ASYNC_PREPARE");
    }();
    return enabled;
}

void callPrepareCudaGraph(py::object attn_pyobj, PyModelInputs& inputs) {
    if (!attn_pyobj || attn_pyobj.is_none()) {
        return;
    }

    if (inputs.attention_inputs_by_tag.empty()) {
        if (py::hasattr(attn_pyobj, "prepare_cuda_graph")) {
            attn_pyobj.attr("prepare_cuda_graph")(inputs.attention_inputs);
        }
        return;
    }

    if (py::isinstance<py::dict>(attn_pyobj)) {
        auto impls = attn_pyobj.cast<py::dict>();
        for (auto item : impls) {
            const auto tag = py::cast<std::string>(item.first);
            const auto it  = inputs.attention_inputs_by_tag.find(tag);
            RTP_LLM_CHECK_WITH_INFO(it != inputs.attention_inputs_by_tag.end(),
                                    "missing CUDA graph attention inputs for implementation tag=%s",
                                    tag.c_str());
            auto impl = item.second;
            RTP_LLM_CHECK_WITH_INFO(py::hasattr(impl, "prepare_cuda_graph"),
                                    "attention implementation for tag=%s has no prepare_cuda_graph",
                                    tag.c_str());
            impl.attr("prepare_cuda_graph")(it->second);
        }
        return;
    }

    if (py::hasattr(attn_pyobj, "prepare_cuda_graph")) {
        attn_pyobj.attr("prepare_cuda_graph")(inputs.attention_inputs_by_tag);
    }
}

#if USING_CUDA || USING_ROCM
void addCudaGraphPrepareFillRegion(
    CudaGraphPrepareFillParams& params, torch::Tensor& tensor, int64_t start, int64_t end, int32_t value) {
    if (!tensor.defined() || !tensor.is_cuda() || end <= start) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32,
                            "cuda graph prepare fill expects int32 CUDA/HIP tensor");
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "cuda graph prepare fill expects contiguous CUDA/HIP tensor");
    RTP_LLM_CHECK_WITH_INFO(start >= 0 && end <= tensor.numel(),
                            "cuda graph prepare fill range [%ld, %ld) exceeds tensor numel %ld",
                            start,
                            end,
                            tensor.numel());
    RTP_LLM_CHECK_WITH_INFO(params.region_count < kMaxCudaGraphPrepareFillRegions,
                            "too many cuda graph prepare fill regions: %d",
                            params.region_count);
    auto& region = params.regions[params.region_count++];
    region.ptr   = tensor.data_ptr<int32_t>() + start;
    region.count = end - start;
    region.value = value;
}

void addCudaGraphPrepareFillRegionFromDevice(CudaGraphPrepareFillParams& params,
                                             torch::Tensor&              tensor,
                                             int64_t                     start,
                                             int64_t                     end,
                                             const torch::Tensor&        value_tensor,
                                             int64_t                     value_index,
                                             int32_t                     value_offset = 0,
                                             int32_t                     step         = 0) {
    const int32_t old_region_count = params.region_count;
    addCudaGraphPrepareFillRegion(params, tensor, start, end, 0);
    if (params.region_count == old_region_count) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(value_tensor.defined() && value_tensor.is_cuda()
                                && value_tensor.scalar_type() == torch::kInt32 && value_index >= 0
                                && value_index < value_tensor.numel(),
                            "cuda graph prepare fill source must be a valid CUDA/HIP int32 element");
    auto& region        = params.regions[params.region_count - 1];
    region.value_ptr    = value_tensor.data_ptr<int32_t>() + value_index;
    region.value_offset = value_offset;
    region.step         = step;
}

void addCudaGraphPrepareIotaRegion(CudaGraphPrepareFillParams& params,
                                   torch::Tensor&              tensor,
                                   int64_t                     start,
                                   int64_t                     end,
                                   int32_t                     first_value,
                                   int32_t                     step) {
    const int32_t old_region_count = params.region_count;
    addCudaGraphPrepareFillRegion(params, tensor, start, end, first_value);
    if (params.region_count != old_region_count) {
        params.regions[params.region_count - 1].step = step;
    }
}

#endif

int inferTotalTokensNoSync(const PyModelInputs& inputs) {
    if (inputs.input_ids.defined() && inputs.input_ids.dim() == 1 && inputs.input_ids.numel() > 0
        && inputs.input_ids.numel() <= std::numeric_limits<int>::max()) {
        return static_cast<int>(inputs.input_ids.size(0));
    }
    return inputs.attention_inputs.total_tokens > 0 ? inputs.attention_inputs.total_tokens : 0;
}

struct BlockTableCopyGeometry {
    int64_t rows = 0;
    int64_t cols = 0;
};

// Hybrid cache groups may expose a common staging row width even though a
// selected graph stores a narrower model-local table. Copying the bounded
// intersection keeps a wider live staging table from overwriting the capture
// buffer; consumers read only lengths they are explicitly given.
BlockTableCopyGeometry blockTableCopyGeometry(const torch::Tensor& src, const torch::Tensor& dst) {
    RTP_LLM_CHECK_WITH_INFO(src.defined() && dst.defined(), "CUDA graph block-table copy requires defined tensors");
    RTP_LLM_CHECK_WITH_INFO(src.scalar_type() == dst.scalar_type(),
                            "CUDA graph block-table dtype mismatch: %s != %s",
                            src.dtype().name(),
                            dst.dtype().name());
    if (src.dim() < 2) {
        RTP_LLM_CHECK_WITH_INFO(
            dst.dim() < 2, "CUDA graph block-table rank mismatch: src_dim=%ld dst_dim=%ld", src.dim(), dst.dim());
        return {1, std::min<int64_t>(src.numel(), dst.numel())};
    }
    RTP_LLM_CHECK_WITH_INFO(src.dim() == 2 && dst.dim() == 2,
                            "CUDA graph block tables must be 1-D or 2-D, got src_dim=%ld dst_dim=%ld",
                            src.dim(),
                            dst.dim());
    RTP_LLM_CHECK_WITH_INFO(src.size(0) <= dst.size(0),
                            "CUDA graph block-table batch exceeds selected graph: %ld > %ld",
                            src.size(0),
                            dst.size(0));
    return {src.size(0), std::min<int64_t>(src.size(1), dst.size(1))};
}

bool usesZeroPadBlockTableCopy(const torch::Tensor& src, const torch::Tensor& dst) {
#if USING_CUDA || USING_ROCM
    return src.defined() && src.numel() > 0 && src.dim() == 2 && src.is_cuda() && dst.defined() && dst.numel() > 0
           && dst.dim() == 2 && dst.is_cuda() && dst.is_contiguous() && src.stride(1) == 1 && dst.stride(1) == 1;
#else
    (void)src;
    (void)dst;
    return false;
#endif
}

}  // namespace

py::object CudaGraphRunner::prepareFmhaImpl(const PyModelInputs& inputs, bool is_cuda_graph) {
    if (isGenerationPrefillCudaGraph()) {
        auto cuda_graph_config = py::module_::import("rtp_llm.config.cuda_graph");
        auto selection_mode    = cuda_graph_config.attr("CudaGraphSelectionMode").attr("GENERATION_PREFILL_GRAPH");
        auto unsupported_error = cuda_graph_config.attr("GenerationPrefillCudaGraphUnsupportedBackend");
        try {
            return py_attn_pyobj_method_(inputs,
                                         py::arg("is_cuda_graph")             = is_cuda_graph,
                                         py::arg("cuda_graph_selection_mode") = selection_mode);
        } catch (py::error_already_set& e) {
            if (e.matches(unsupported_error)) {
                throw GenerationPrefillCudaGraphUnsupportedBackendError(e.what());
            }
            throw;
        }
    }
    return py_attn_pyobj_method_(inputs, is_cuda_graph);
}

bool CudaGraphRunner::computeRequiresHostMirrors(const py::object& attn_pyobj) const {
    if (!py_after_replay_method_.is_none() || isGenerationPrefillCudaGraph() || isEmbeddingStylePrefillCudaGraph()
        || !attn_pyobj || attn_pyobj.is_none()) {
        return true;
    }
    py::gil_scoped_acquire gil;
    auto                   impl_requires_mirrors = [](py::handle impl) -> bool {
        if (py::hasattr(impl, "bounds_by_tag") && py::bool_(impl.attr("bounds_by_tag"))) {
            return true;
        }
        if (!py::hasattr(impl, "requires_host_mirrors")) {
            return true;
        }
        return impl.attr("requires_host_mirrors").cast<bool>();
    };
    if (py::isinstance<py::dict>(attn_pyobj)) {
        auto d = attn_pyobj.cast<py::dict>();
        if (d.empty()) {
            return true;
        }
        for (auto item : d) {
            if (impl_requires_mirrors(item.second)) {
                return true;
            }
        }
        return false;
    }
    return impl_requires_mirrors(attn_pyobj);
}

namespace {

#if USING_CUDA
bool isValidDirectInt32Vec(const at::Tensor& t, int64_t min_len, const c10::Device& device) {
    return t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.dim() == 1
           && t.device() == device && t.numel() >= min_len && t.numel() <= std::numeric_limits<int32_t>::max();
}

bool isValidDirectBt2D(const at::Tensor& t, int64_t min_rows, const c10::Device& device) {
    return t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.dim() == 2
           && t.device() == device && t.size(0) >= min_rows && t.size(1) > 0
           && t.size(0) <= std::numeric_limits<int32_t>::max()
           && t.size(1) <= std::numeric_limits<int32_t>::max();
}

template <typename CacheT>
bool populateDirectHiddensMeta(const CaptureMemoryHold& mem_hold,
                               int64_t                  min_rows,
                               const c10::Device&       device,
                               CacheT&                  cache) {
    const auto& hiddens = mem_hold.py_model_inputs_.input_hiddens;
    if (!hiddens.defined() || hiddens.numel() <= 0) {
        return true;
    }
    if (!hiddens.is_cuda() || !hiddens.is_contiguous() || hiddens.dim() != 2 || hiddens.device() != device
        || hiddens.size(0) < min_rows || hiddens.size(1) <= 0 || hiddens.nbytes() <= 0) {
        return false;
    }
    cache.has_hiddens       = true;
    cache.hiddens_ptr       = hiddens.data_ptr();
    cache.cap_hiddens_rows  = hiddens.size(0);
    cache.hiddens_cols      = hiddens.size(1);
    cache.cap_hiddens_bytes = static_cast<int64_t>(hiddens.nbytes());
    cache.hiddens_elem_size = hiddens.element_size();
    cache.hiddens_dtype     = hiddens.scalar_type();
    return true;
}

bool collectDirectBlockTablesMeta(const CaptureMemoryHold&                                 mem_hold,
                                  int64_t                                                  captured_bs,
                                  const c10::Device&                                       device,
                                  const std::vector<std::string>&                          kv_cache_group_tags,
                                  std::vector<CaptureMemoryHold::DirectStep0BlockTableDst>& out_tables) {
    const auto& pmi = mem_hold.py_model_inputs_;
    if (kv_cache_group_tags.size() <= 1) {
        const auto& dst_bt = pmi.attention_inputs.kv_cache_kernel_block_id_device;
        if (!pmi.attention_inputs_by_tag.empty() || !isValidDirectBt2D(dst_bt, captured_bs, device)) {
            return false;
        }
        out_tables.push_back(CaptureMemoryHold::DirectStep0BlockTableDst{"",
                                                                         dst_bt.data_ptr<int32_t>(),
                                                                         static_cast<int32_t>(dst_bt.size(0)),
                                                                         static_cast<int32_t>(dst_bt.size(1))});
        return true;
    }
    if (pmi.attention_inputs_by_tag.size() != kv_cache_group_tags.size()
        || kv_cache_group_tags.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0BlockTables)) {
        return false;
    }
    for (const auto& tag : kv_cache_group_tags) {
        const auto it = pmi.attention_inputs_by_tag.find(tag);
        if (it == pmi.attention_inputs_by_tag.end()
            || !isValidDirectBt2D(it->second.kv_cache_kernel_block_id_device, captured_bs, device)) {
            return false;
        }
        const auto& dst_bt = it->second.kv_cache_kernel_block_id_device;
        out_tables.push_back(CaptureMemoryHold::DirectStep0BlockTableDst{tag,
                                                                         dst_bt.data_ptr<int32_t>(),
                                                                         static_cast<int32_t>(dst_bt.size(0)),
                                                                         static_cast<int32_t>(dst_bt.size(1))});
    }
    return true;
}

template <typename CacheT>
bool validateAndBindDirectBlockTables(int                                                       batch_size,
                                      const CacheT&                                             cache,
                                      const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
                                      mtp_device_kernels::DirectDecodeStep0BlockTableDesc*      out_descs) {
    if (block_tables_by_tag.size() != cache.block_tables.size()
        || cache.block_tables.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0BlockTables)) {
        return false;
    }
    for (size_t i = 0; i < cache.block_tables.size(); ++i) {
        const auto&          dst_bt = cache.block_tables[i];
        const torch::Tensor* src_bt = nullptr;
        for (const auto& entry : block_tables_by_tag) {
            if (entry.first == dst_bt.tag) {
                src_bt = &entry.second;
                break;
            }
        }
        if (src_bt == nullptr || !src_bt->defined() || !src_bt->is_cuda()
            || src_bt->scalar_type() != torch::kInt32 || src_bt->device() != cache.device || src_bt->dim() != 2
            || src_bt->stride(1) != 1 || src_bt->size(0) != batch_size || src_bt->size(1) <= 0
            || src_bt->stride(0) < src_bt->size(1) || src_bt->stride(0) > std::numeric_limits<int32_t>::max()
            || batch_size > dst_bt.rows) {
            return false;
        }
        const int32_t copy_cols = static_cast<int32_t>(std::min<int64_t>(src_bt->size(1), dst_bt.cols));
        out_descs[i]            = mtp_device_kernels::DirectDecodeStep0BlockTableDesc{
            src_bt->data_ptr<int32_t>(),
            dst_bt.ptr,
            copy_cols,
            static_cast<int32_t>(src_bt->stride(0)),
            dst_bt.rows,
            dst_bt.cols};
    }
    return true;
}

template <typename CacheT>
bool validateDirectHiddensReplayInput(const torch::Tensor& input_hiddens, int64_t expected_rows, const CacheT& cache) {
    const bool live_has_hiddens = input_hiddens.defined() && input_hiddens.numel() > 0;
    if (live_has_hiddens != cache.has_hiddens) {
        return false;
    }
    if (!live_has_hiddens) {
        return true;
    }
    return input_hiddens.is_cuda() && input_hiddens.is_contiguous() && input_hiddens.dim() == 2
           && input_hiddens.device() == cache.device && input_hiddens.size(0) == expected_rows
           && input_hiddens.size(1) == cache.hiddens_cols && input_hiddens.scalar_type() == cache.hiddens_dtype
           && expected_rows <= cache.cap_hiddens_rows;
}
#endif

struct DirectImplEntry {
    std::string tag;
    py::object  impl;
    at::Tensor  expected_bt;
};

#if USING_CUDA
int32_t findDirectBlockTableIndex(const std::vector<CaptureMemoryHold::DirectStep0BlockTableDst>& block_tables,
                                  const std::string&                                           tag) {
    for (size_t i = 0; i < block_tables.size(); ++i) {
        if (block_tables[i].tag == tag) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}
#endif

bool registerDirectKvOffsetTarget(const at::Tensor&                                          kv_off,
                                  int64_t                                                    cg_n,
                                  int32_t                                                    bt_idx,
                                  int32_t                                                    bt_cols,
                                  const c10::Device&                                         device,
                                  std::vector<CaptureMemoryHold::DirectStep0KvOffsetTarget>& targets,
                                  std::vector<at::Tensor>&                                   buffers) {
    if (!kv_off.defined() || !kv_off.is_cuda() || kv_off.scalar_type() != torch::kInt32 || !kv_off.is_contiguous()
        || kv_off.device() != device) {
        return false;
    }
    const bool valid_3d =
        kv_off.dim() == 3 && kv_off.size(0) == cg_n && kv_off.size(1) == 2 && kv_off.size(2) == bt_cols;
    const bool valid_4d = kv_off.dim() == 4 && kv_off.size(0) == cg_n && kv_off.size(1) == 1 && kv_off.size(2) == 2
                          && kv_off.size(3) == bt_cols;
    if (!valid_3d && !valid_4d) {
        return false;
    }
    int32_t* ptr = kv_off.data_ptr<int32_t>();
    for (const auto& existing : targets) {
        if (existing.ptr == ptr) {
            return true;
        }
    }
    targets.push_back(CaptureMemoryHold::DirectStep0KvOffsetTarget{ptr, bt_idx, static_cast<int32_t>(cg_n), bt_cols});
    buffers.push_back(kv_off);
    return true;
}

}  // namespace

void CudaGraphRunner::initDirectContinuation(CaptureMemoryHold& mem_hold) const {
    mem_hold.direct_continuation_ready_ = false;
    mem_hold.direct_fmha_seq_lens_buffers_.clear();
    mem_hold.direct_rope_seq_lens_buffers_.clear();
    mem_hold.direct_fmha_kv_offset_buffers_.clear();
    mem_hold.direct_step0_cache_ = {};

    if (is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || !py_after_replay_method_.is_none() || !mem_hold.attn_pyobj_ || mem_hold.attn_pyobj_.is_none()) {
        return;
    }

    const auto&   seq_plus_1_dev = mem_hold.py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device;
    const int64_t captured_bs =
        mem_hold.py_model_inputs_.input_ids.defined() ? mem_hold.py_model_inputs_.input_ids.numel() : 0;
    auto is_valid_seq_buf = [&](const at::Tensor& t, int64_t min_len) {
        return t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.dim() == 1
               && t.numel() >= min_len && t.device() == seq_plus_1_dev.device();
    };
    if (captured_bs <= 0 || !seq_plus_1_dev.defined() || !seq_plus_1_dev.is_cuda()
        || seq_plus_1_dev.scalar_type() != torch::kInt32 || !seq_plus_1_dev.is_contiguous()
        || seq_plus_1_dev.dim() != 1 || seq_plus_1_dev.numel() < captured_bs) {
        return;
    }

    try {
        py::gil_scoped_acquire       gil;
        std::vector<DirectImplEntry> impl_entries;
        if (py::isinstance<py::dict>(mem_hold.attn_pyobj_)) {
            if (mem_hold.py_model_inputs_.attention_inputs_by_tag.empty()) {
                return;
            }
            auto impl_dict = mem_hold.attn_pyobj_.cast<py::dict>();
            if (impl_dict.empty()) {
                return;
            }
            for (auto item : impl_dict) {
                const auto tag = py::cast<std::string>(item.first);
                const auto it  = mem_hold.py_model_inputs_.attention_inputs_by_tag.find(tag);
                if (it == mem_hold.py_model_inputs_.attention_inputs_by_tag.end()) {
                    return;
                }
                const auto& tagged_seq_plus_1 = it->second.sequence_lengths_plus_1_device;
                if (!tagged_seq_plus_1.defined() || tagged_seq_plus_1.data_ptr() != seq_plus_1_dev.data_ptr()
                    || tagged_seq_plus_1.numel() < captured_bs) {
                    return;
                }
                impl_entries.push_back(DirectImplEntry{
                    tag, py::reinterpret_borrow<py::object>(item.second), it->second.kv_cache_kernel_block_id_device});
            }
        } else {
            if (!mem_hold.py_model_inputs_.attention_inputs_by_tag.empty()) {
                return;
            }
            impl_entries.push_back(DirectImplEntry{
                "", mem_hold.attn_pyobj_, mem_hold.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device});
        }

        const auto                                             device = seq_plus_1_dev.device();
        std::vector<at::Tensor>                                fmha_buffers;
        std::vector<at::Tensor>                                rope_buffers;
        std::vector<at::Tensor>                                kv_offset_buffers;
        std::vector<CaptureMemoryHold::DirectStep0SeqTarget>   step0_seq_targets;
        std::vector<CaptureMemoryHold::DirectStep0KvOffsetTarget> step0_kv_offset_targets;
        std::vector<std::pair<std::string, const int32_t*>>    step0_kv_offset_bt_refs;
        bool step0_compatible = !mem_hold.requires_host_mirrors_ && engram_window_size_ == 0;
        fmha_buffers.reserve(impl_entries.size());

        for (const auto& entry : impl_entries) {
            const auto& impl        = entry.impl;
            const auto& expected_bt = entry.expected_bt;
            if (py::hasattr(impl, "bounds_by_tag") && py::bool_(impl.attr("bounds_by_tag"))) {
                return;
            }
            if (!py::hasattr(impl, "_cg") || !py::hasattr(impl, "prepare_cuda_graph")) {
                return;
            }
            py::object cg = impl.attr("_cg");
            if (cg.is_none() || !py::hasattr(cg, "seq_lens")) {
                return;
            }
            if (py::hasattr(impl, "write_cache_store_impl") && !impl.attr("write_cache_store_impl").is_none()) {
                return;
            }
            int64_t cg_n = captured_bs;
            if (py::hasattr(cg, "N") && !cg.attr("N").is_none()) {
                cg_n = cg.attr("N").cast<int64_t>();
                if (cg_n < captured_bs) {
                    return;
                }
            }
            auto fmha_seq_lens = cg.attr("seq_lens").cast<at::Tensor>();
            if (!is_valid_seq_buf(fmha_seq_lens, cg_n)) {
                return;
            }
            if (fmha_seq_lens.numel() != cg_n || cg_n > std::numeric_limits<int32_t>::max()) {
                step0_compatible = false;
            } else {
                step0_seq_targets.push_back(CaptureMemoryHold::DirectStep0SeqTarget{
                    fmha_seq_lens.data_ptr<int32_t>(), static_cast<int32_t>(cg_n), false});
            }
            if (py::hasattr(impl, "fmha_params")) {
                py::object fp = impl.attr("fmha_params");
                if (!fp.is_none() && py::hasattr(fp, "block_tables")) {
                    py::object bt_obj = fp.attr("block_tables");
                    if (!bt_obj.is_none()) {
                        auto bt = bt_obj.cast<at::Tensor>();
                        if (!bt.defined() || !bt.is_cuda() || !expected_bt.defined()
                            || bt.data_ptr() != expected_bt.data_ptr()) {
                            step0_compatible = false;
                        }
                    }
                }
            }
            fmha_buffers.push_back(std::move(fmha_seq_lens));

            at::Tensor cg_kv_off;
            if (py::hasattr(cg, "kv_cache_offset") && !cg.attr("kv_cache_offset").is_none()) {
                cg_kv_off = cg.attr("kv_cache_offset").cast<at::Tensor>();
                if (!expected_bt.defined() || !expected_bt.is_cuda() || expected_bt.scalar_type() != torch::kInt32
                    || expected_bt.dim() != 2 || expected_bt.size(1) <= 0
                    || expected_bt.size(1) > std::numeric_limits<int32_t>::max()
                    || cg_n > std::numeric_limits<int32_t>::max()) {
                    return;
                }
                const size_t prev_count = step0_kv_offset_targets.size();
                if (!registerDirectKvOffsetTarget(cg_kv_off,
                                                  cg_n,
                                                  0,
                                                  static_cast<int32_t>(expected_bt.size(1)),
                                                  device,
                                                  step0_kv_offset_targets,
                                                  kv_offset_buffers)) {
                    return;
                }
                if (step0_kv_offset_targets.size() > prev_count) {
                    step0_kv_offset_bt_refs.emplace_back(entry.tag, expected_bt.data_ptr<int32_t>());
                }
            }

            const bool need_rope =
                py::hasattr(impl, "need_rope_kv_cache") && py::cast<bool>(impl.attr("need_rope_kv_cache"));
            if (need_rope) {
                if (!py::hasattr(impl, "_get_fusable_rope_seq_lens_buffer")) {
                    return;
                }
                py::object rope_obj = impl.attr("_get_fusable_rope_seq_lens_buffer")();
                if (rope_obj.is_none()) {
                    return;
                }
                auto rope_seq_lens = rope_obj.cast<at::Tensor>();
                if (!is_valid_seq_buf(rope_seq_lens, cg_n)) {
                    return;
                }
                bool bound_to_rope_buf = false;
                if (py::hasattr(impl, "_fused_decode_seq_lens")) {
                    py::object fused_sl = impl.attr("_fused_decode_seq_lens");
                    if (!fused_sl.is_none()) {
                        auto t = fused_sl.cast<at::Tensor>();
                        if (t.data_ptr() != rope_seq_lens.data_ptr()) {
                            return;
                        }
                        bound_to_rope_buf = true;
                    }
                }
                if (py::hasattr(impl, "rope_params")) {
                    py::object rp = impl.attr("rope_params");
                    if (!rp.is_none()) {
                        if (py::hasattr(rp, "sequence_lengths")) {
                            py::object rp_sl = rp.attr("sequence_lengths");
                            if (!rp_sl.is_none()) {
                                auto t = rp_sl.cast<at::Tensor>();
                                if (t.data_ptr() != rope_seq_lens.data_ptr()) {
                                    return;
                                }
                                bound_to_rope_buf = true;
                            }
                        }
                        if (py::hasattr(rp, "kv_cache_offset") && !rp.attr("kv_cache_offset").is_none()) {
                            auto rp_kv_off = rp.attr("kv_cache_offset").cast<at::Tensor>();
                            if (!cg_kv_off.defined() || rp_kv_off.data_ptr() != cg_kv_off.data_ptr()) {
                                return;
                            }
                        }
                    }
                }
                if ((py::hasattr(impl, "_fused_decode_seq_lens") || py::hasattr(impl, "rope_params"))
                    && !bound_to_rope_buf) {
                    return;
                }
                if (rope_seq_lens.numel() != cg_n || cg_n > std::numeric_limits<int32_t>::max()) {
                    step0_compatible = false;
                } else {
                    step0_seq_targets.push_back(CaptureMemoryHold::DirectStep0SeqTarget{
                        rope_seq_lens.data_ptr<int32_t>(), static_cast<int32_t>(cg_n), true});
                }
                rope_buffers.push_back(std::move(rope_seq_lens));
            }
        }

        mem_hold.direct_fmha_seq_lens_buffers_  = std::move(fmha_buffers);
        mem_hold.direct_rope_seq_lens_buffers_  = std::move(rope_buffers);
        mem_hold.direct_fmha_kv_offset_buffers_ = std::move(kv_offset_buffers);
        mem_hold.direct_continuation_ready_     = !mem_hold.direct_fmha_seq_lens_buffers_.empty();

#if USING_CUDA
        if (mem_hold.direct_continuation_ready_ && step0_compatible) {
            const auto&                               pmi = mem_hold.py_model_inputs_;
            CaptureMemoryHold::DirectDecodeStep0Cache step0;
            bool ok = mem_hold.lm_head_logits_.defined() && captured_bs <= std::numeric_limits<int32_t>::max()
                      && device.is_cuda() && isValidDirectInt32Vec(pmi.input_ids, captured_bs, device)
                      && isValidDirectInt32Vec(seq_plus_1_dev, captured_bs, device)
                      && isValidDirectInt32Vec(pmi.attention_inputs.decode_cu_seqlens_device, captured_bs + 1, device)
                      && step0_seq_targets.size()
                             <= static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)
                      && step0_kv_offset_targets.size()
                             <= static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets);
            if (ok) {
                step0.captured_bs    = static_cast<int32_t>(captured_bs);
                step0.device         = device;
                step0.input_ids_ptr  = pmi.input_ids.data_ptr<int32_t>();
                step0.cap_input_ids  = static_cast<int32_t>(pmi.input_ids.numel());
                step0.seq_plus_1_ptr = seq_plus_1_dev.data_ptr<int32_t>();
                step0.cap_seq_plus_1 = static_cast<int32_t>(seq_plus_1_dev.numel());
                step0.seq_targets    = std::move(step0_seq_targets);
                ok                   = populateDirectHiddensMeta(mem_hold, captured_bs, device, step0);

                if (ok && position_id_len_factor_ > 0) {
                    const int64_t min_pos_numel = captured_bs * static_cast<int64_t>(position_id_len_factor_);
                    ok                          = isValidDirectInt32Vec(pmi.combo_position_ids, min_pos_numel, device);
                    if (ok) {
                        step0.pos_ids_ptr = pmi.combo_position_ids.data_ptr<int32_t>();
                        step0.cap_pos_ids = static_cast<int32_t>(pmi.combo_position_ids.numel());
                    }
                }

                if (ok) {
                    ok = collectDirectBlockTablesMeta(
                        mem_hold, captured_bs, device, kv_cache_group_tags_, step0.block_tables);
                }
                if (ok && !step0_kv_offset_targets.empty()) {
                    for (size_t j = 0; j < step0_kv_offset_targets.size(); ++j) {
                        const int32_t bt_idx =
                            findDirectBlockTableIndex(step0.block_tables, step0_kv_offset_bt_refs[j].first);
                        if (bt_idx < 0 || step0_kv_offset_bt_refs[j].second != step0.block_tables[bt_idx].ptr
                            || step0_kv_offset_targets[j].cols != step0.block_tables[bt_idx].cols) {
                            ok = false;
                            break;
                        }
                        step0_kv_offset_targets[j].block_table_idx = bt_idx;
                    }
                    if (ok) {
                        step0.kv_offset_targets = std::move(step0_kv_offset_targets);
                    }
                }
            }
            if (ok) {
                step0.ready                  = true;
                mem_hold.direct_step0_cache_ = std::move(step0);
            }
        }
#else
        (void)step0_compatible;
        (void)step0_seq_targets;
        (void)step0_kv_offset_targets;
        (void)step0_kv_offset_bt_refs;
#endif
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("Failed to initialize zero-GIL direct decode continuation; using fallback: %s", e.what());
        mem_hold.direct_continuation_ready_ = false;
        mem_hold.direct_fmha_seq_lens_buffers_.clear();
        mem_hold.direct_rope_seq_lens_buffers_.clear();
        mem_hold.direct_fmha_kv_offset_buffers_.clear();
        mem_hold.direct_step0_cache_ = {};
    }
}

void CudaGraphRunner::initDirectMultiToken(CaptureMemoryHold& mem_hold) const {
    mem_hold.direct_multi_token_cache_ = {};
    if (!is_target_verify_ && !isMtpDraftPrefillCudaGraph()) {
        return;
    }
    mem_hold.direct_fmha_kv_offset_buffers_.clear();
#if !USING_CUDA
    return;
#else
    if (isGenerationPrefillCudaGraph() || isEmbeddingStylePrefillCudaGraph() || mem_hold.requires_host_mirrors_
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none() || !mem_hold.attn_pyobj_
        || mem_hold.attn_pyobj_.is_none() || num_tokens_per_bs_ <= 0) {
        return;
    }
    const bool is_draft_extend = isMtpDraftPrefillCudaGraph();
    if (is_draft_extend && num_tokens_per_bs_ >= 16) {
        return;
    }

    const auto& pmi        = mem_hold.py_model_inputs_;
    const auto& pfx_dev    = pmi.attention_inputs.prefix_lengths_device;
    const auto& in_dev     = pmi.attention_inputs.input_lengths_device;
    const auto& cu_seq_dev = pmi.attention_inputs.cu_seqlens_device;
    const auto& cu_kv_dev  = pmi.attention_inputs.cu_kv_seqlens_device;
    if (!pfx_dev.defined() || !pfx_dev.is_cuda()) {
        return;
    }
    const auto    device      = pfx_dev.device();
    const int64_t captured_bs = in_dev.defined() ? in_dev.numel() : 0;
    const int64_t cap_tokens  = pmi.input_ids.defined() ? pmi.input_ids.numel() : 0;
    if (!device.is_cuda() || captured_bs <= 0 || captured_bs > std::numeric_limits<int32_t>::max() || cap_tokens <= 0
        || cap_tokens > captured_bs * num_tokens_per_bs_ || !isValidDirectInt32Vec(in_dev, captured_bs, device)
        || !isValidDirectInt32Vec(pfx_dev, captured_bs, device)
        || !isValidDirectInt32Vec(cu_seq_dev, captured_bs + 1, device)
        || !isValidDirectInt32Vec(cu_kv_dev, captured_bs + 1, device)
        || !isValidDirectInt32Vec(pmi.input_ids, cap_tokens, device)) {
        return;
    }

    const auto& seq_plus_1_dev = pmi.attention_inputs.sequence_lengths_plus_1_device;
    if (!is_draft_extend) {
        if (cap_tokens != captured_bs * num_tokens_per_bs_
            || !isValidDirectInt32Vec(seq_plus_1_dev, captured_bs, device)) {
            return;
        }
    }

    if (!mem_hold.decoder_layer_hidden_states_.defined() || !mem_hold.decoder_layer_hidden_states_.is_cuda()
        || mem_hold.decoder_layer_hidden_states_.device() != device || mem_hold.decoder_layer_hidden_states_.dim() != 2
        || mem_hold.decoder_layer_hidden_states_.size(0) < cap_tokens) {
        return;
    }
    if (mem_hold.mtp_target_hidden_states_.defined()
        && (!mem_hold.mtp_target_hidden_states_.is_cuda() || mem_hold.mtp_target_hidden_states_.device() != device
            || mem_hold.mtp_target_hidden_states_.dim() != 2
            || mem_hold.mtp_target_hidden_states_.size(0) < cap_tokens)) {
        return;
    }
    const bool has_lm_indexes = is_draft_extend && static_cast<bool>(post_forward_logits_fn_);
    if (has_lm_indexes) {
        if (!isValidDirectInt32Vec(pmi.lm_output_indexes, captured_bs, device) || !mem_hold.lm_head_logits_.defined()
            || !mem_hold.lm_head_logits_.is_cuda() || mem_hold.lm_head_logits_.device() != device
            || mem_hold.lm_head_logits_.dim() != 2 || mem_hold.lm_head_logits_.size(0) < captured_bs) {
            return;
        }
        if (mem_hold.lm_head_selected_hidden_.defined()
            && (!mem_hold.lm_head_selected_hidden_.is_cuda() || mem_hold.lm_head_selected_hidden_.device() != device
                || mem_hold.lm_head_selected_hidden_.dim() != 2
                || mem_hold.lm_head_selected_hidden_.size(0) < captured_bs)) {
            return;
        }
    } else {
        if (!mem_hold.lm_head_logits_.defined() || !mem_hold.lm_head_logits_.is_cuda()
            || mem_hold.lm_head_logits_.device() != device || mem_hold.lm_head_logits_.dim() != 2
            || mem_hold.lm_head_logits_.size(0) < cap_tokens) {
            return;
        }
    }

    try {
        py::gil_scoped_acquire gil;

        std::vector<DirectImplEntry> impl_entries;
        if (py::isinstance<py::dict>(mem_hold.attn_pyobj_)) {
            if (pmi.attention_inputs_by_tag.empty()) {
                return;
            }
            auto impl_dict = mem_hold.attn_pyobj_.cast<py::dict>();
            if (impl_dict.empty()) {
                return;
            }
            for (auto item : impl_dict) {
                const auto tag = py::cast<std::string>(item.first);
                const auto it  = pmi.attention_inputs_by_tag.find(tag);
                if (it == pmi.attention_inputs_by_tag.end()) {
                    return;
                }
                const auto& tagged = it->second;
                if (!tagged.prefix_lengths_device.defined()
                    || tagged.prefix_lengths_device.data_ptr() != pfx_dev.data_ptr()
                    || !tagged.input_lengths_device.defined()
                    || tagged.input_lengths_device.data_ptr() != in_dev.data_ptr()
                    || !tagged.cu_seqlens_device.defined()
                    || tagged.cu_seqlens_device.data_ptr() != cu_seq_dev.data_ptr()
                    || !tagged.cu_kv_seqlens_device.defined()
                    || tagged.cu_kv_seqlens_device.data_ptr() != cu_kv_dev.data_ptr()) {
                    return;
                }
                if (!is_draft_extend
                    && (!tagged.sequence_lengths_plus_1_device.defined()
                        || tagged.sequence_lengths_plus_1_device.data_ptr() != seq_plus_1_dev.data_ptr())) {
                    return;
                }
                impl_entries.push_back(DirectImplEntry{
                    tag, py::reinterpret_borrow<py::object>(item.second), tagged.kv_cache_kernel_block_id_device});
            }
        } else {
            if (!pmi.attention_inputs_by_tag.empty()) {
                return;
            }
            impl_entries.push_back(
                DirectImplEntry{"", mem_hold.attn_pyobj_, pmi.attention_inputs.kv_cache_kernel_block_id_device});
        }

        CaptureMemoryHold::DirectMultiTokenCache cache;
        cache.is_draft_extend    = is_draft_extend;
        cache.captured_bs        = static_cast<int32_t>(captured_bs);
        cache.tokens_per_bs      = num_tokens_per_bs_;
        cache.cap_tokens         = static_cast<int32_t>(cap_tokens);
        cache.device             = device;
        cache.input_ids_ptr      = pmi.input_ids.data_ptr<int32_t>();
        cache.cap_input_ids      = static_cast<int32_t>(pmi.input_ids.numel());
        cache.prefix_lengths_ptr = pfx_dev.data_ptr<int32_t>();
        cache.input_lengths_ptr  = in_dev.data_ptr<int32_t>();
        cache.cu_seqlens_ptr     = cu_seq_dev.data_ptr<int32_t>();
        cache.cu_kv_seqlens_ptr  = cu_kv_dev.data_ptr<int32_t>();
        if (!is_draft_extend) {
            cache.seq_plus_1_ptr = seq_plus_1_dev.data_ptr<int32_t>();
            cache.cap_seq_plus_1 = static_cast<int32_t>(seq_plus_1_dev.numel());
        }
        if (has_lm_indexes) {
            cache.has_lm_output_indexes = true;
            cache.lm_output_indexes_ptr = pmi.lm_output_indexes.data_ptr<int32_t>();
            cache.cap_lm_output_indexes = static_cast<int32_t>(pmi.lm_output_indexes.numel());
        }

        if (!collectDirectBlockTablesMeta(mem_hold, captured_bs, device, kv_cache_group_tags_, cache.block_tables)) {
            return;
        }

        std::vector<at::Tensor> fmha_seq_buffers;
        std::vector<at::Tensor> kv_offset_buffers;
        fmha_seq_buffers.reserve(impl_entries.size());

        for (const auto& entry : impl_entries) {
            const auto& impl = entry.impl;
            if (!impl || impl.is_none()
                || (py::hasattr(impl, "bounds_by_tag") && py::bool_(impl.attr("bounds_by_tag")))) {
                return;
            }
            if (!py::hasattr(impl, "_cg") || !py::hasattr(impl, "prepare_cuda_graph")
                || py::hasattr(impl, "_get_fusable_rope_seq_lens_buffer")) {
                return;
            }
            if (py::hasattr(impl, "write_cache_store_impl") && !impl.attr("write_cache_store_impl").is_none()) {
                return;
            }
            const int32_t bt_idx = findDirectBlockTableIndex(cache.block_tables, entry.tag);
            if (bt_idx < 0) {
                return;
            }
            const auto& bt_meta = cache.block_tables[bt_idx];
            if (!entry.expected_bt.defined() || entry.expected_bt.data_ptr() != bt_meta.ptr) {
                return;
            }

            py::object cg = impl.attr("_cg");
            if (cg.is_none() || !py::hasattr(cg, "seq_lens")) {
                return;
            }
            int64_t cg_n = captured_bs;
            if (py::hasattr(cg, "N") && !cg.attr("N").is_none()) {
                cg_n = cg.attr("N").cast<int64_t>();
                if (cg_n < captured_bs || cg_n > std::numeric_limits<int32_t>::max()) {
                    return;
                }
            }
            auto fmha_seq_lens = cg.attr("seq_lens").cast<at::Tensor>();
            if (!isValidDirectInt32Vec(fmha_seq_lens, cg_n, device) || fmha_seq_lens.numel() != cg_n) {
                return;
            }
            cache.seq_targets.push_back(CaptureMemoryHold::DirectStep0SeqTarget{
                fmha_seq_lens.data_ptr<int32_t>(), static_cast<int32_t>(cg_n), false});
            fmha_seq_buffers.push_back(std::move(fmha_seq_lens));

            if (py::hasattr(impl, "fmha_params")) {
                py::object fp = impl.attr("fmha_params");
                if (!fp.is_none()) {
                    if (py::hasattr(fp, "block_tables")) {
                        py::object bt_obj = fp.attr("block_tables");
                        if (!bt_obj.is_none()) {
                            auto bt = bt_obj.cast<at::Tensor>();
                            if (!bt.defined() || !bt.is_cuda() || bt.data_ptr() != bt_meta.ptr) {
                                return;
                            }
                        }
                    }
                    if (is_draft_extend && py::hasattr(fp, "max_q_len") && !fp.attr("max_q_len").is_none()) {
                        const int64_t max_q_len = fp.attr("max_q_len").cast<int64_t>();
                        if (max_q_len <= 0 || max_q_len >= 16) {
                            return;
                        }
                    }
                }
            }

            if (py::hasattr(cg, "kv_cache_offset") && !cg.attr("kv_cache_offset").is_none()) {
                if (!registerDirectKvOffsetTarget(cg.attr("kv_cache_offset").cast<at::Tensor>(),
                                                  cg_n,
                                                  bt_idx,
                                                  bt_meta.cols,
                                                  device,
                                                  cache.kv_offset_targets,
                                                  kv_offset_buffers)) {
                    return;
                }
            }

            const bool need_rope =
                py::hasattr(impl, "need_rope_kv_cache") && py::cast<bool>(impl.attr("need_rope_kv_cache"));
            if (need_rope) {
                const bool use_fused_fp8 =
                    py::hasattr(impl, "_use_fused_rope_fp8") && py::cast<bool>(impl.attr("_use_fused_rope_fp8"));
                if (!use_fused_fp8) {
                    if (!py::hasattr(impl, "rope_params") || impl.attr("rope_params").is_none()) {
                        return;
                    }
                    py::object rp = impl.attr("rope_params");
                    if (py::hasattr(rp, "cu_seqlens") && !rp.attr("cu_seqlens").is_none()
                        && rp.attr("cu_seqlens").cast<at::Tensor>().data_ptr() != cu_seq_dev.data_ptr()) {
                        return;
                    }
                    if (py::hasattr(rp, "cu_kv_seqlens") && !rp.attr("cu_kv_seqlens").is_none()
                        && rp.attr("cu_kv_seqlens").cast<at::Tensor>().data_ptr() != cu_kv_dev.data_ptr()) {
                        return;
                    }
                    if (!py::hasattr(rp, "prefix_lengths_device") || rp.attr("prefix_lengths_device").is_none()
                        || rp.attr("prefix_lengths_device").cast<at::Tensor>().data_ptr() != pfx_dev.data_ptr()) {
                        return;
                    }
                    if (py::hasattr(rp, "padding_offset") && !rp.attr("padding_offset").is_none()) {
                        auto po = rp.attr("padding_offset").cast<at::Tensor>();
                        if (!po.defined() || !po.is_cuda() || po.device() != device) {
                            return;
                        }
                    }
                    if (position_id_len_factor_ > 0 && py::hasattr(rp, "position_ids")
                        && !rp.attr("position_ids").is_none()
                        && (!pmi.combo_position_ids.defined()
                            || rp.attr("position_ids").cast<at::Tensor>().data_ptr()
                                   != pmi.combo_position_ids.data_ptr())) {
                        return;
                    }
                    if (py::hasattr(rp, "kv_cache_offset") && !rp.attr("kv_cache_offset").is_none()) {
                        if (!registerDirectKvOffsetTarget(rp.attr("kv_cache_offset").cast<at::Tensor>(),
                                                          cg_n,
                                                          bt_idx,
                                                          bt_meta.cols,
                                                          device,
                                                          cache.kv_offset_targets,
                                                          kv_offset_buffers)) {
                            return;
                        }
                    }
                }
            }
        }

        if (cache.seq_targets.empty()
            || cache.seq_targets.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)
            || cache.kv_offset_targets.size()
                   > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)) {
            return;
        }

        // initCapture() allocates input_hiddens for all non-generation-prefill roles,
        // whereas target_verify only accepts empty last_hidden_states.
        if (is_draft_extend && !populateDirectHiddensMeta(mem_hold, cap_tokens, device, cache)) {
            return;
        }

        if (position_id_len_factor_ > 0) {
            const int64_t min_pos_numel = cap_tokens * static_cast<int64_t>(position_id_len_factor_);
            if (!isValidDirectInt32Vec(pmi.combo_position_ids, min_pos_numel, device)) {
                return;
            }
            cache.pos_ids_ptr = pmi.combo_position_ids.data_ptr<int32_t>();
            cache.cap_pos_ids = static_cast<int32_t>(pmi.combo_position_ids.numel());
        }

        cache.ready                            = true;
        mem_hold.direct_fmha_seq_lens_buffers_ = std::move(fmha_seq_buffers);
        mem_hold.direct_fmha_kv_offset_buffers_ = std::move(kv_offset_buffers);
        mem_hold.direct_multi_token_cache_     = std::move(cache);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("Failed to initialize zero-GIL direct multi-token cache; using fallback: %s", e.what());
        mem_hold.direct_fmha_seq_lens_buffers_.clear();
        mem_hold.direct_fmha_kv_offset_buffers_.clear();
        mem_hold.direct_multi_token_cache_ = {};
    }
#endif
}

// clang-format off
// CUDA Graph Mode Configuration Table:
// +--------------------------------+-----------------------------+--------------------------------------+--------------+
// | Model Type                     | is_prefill_cuda_graph_mode_ | num_tokens_per_bs_                   | 是否已经支持   |
// +--------------------------------+-----------------------------+--------------------------------------+--------------+
// | Draft Model (prefill)          | true                        | gen_num_per_cycle + 1                | yes          |
// | Target Model (verify)          | false                       | gen_num_per_cycle + 1                | yes          |
// | Draft Model (decode)           | false                       | 1                                    | yes          |
// | Embedding Model (prefill)      | true                        | max_seq_len                          | yes          |
// | Normal Model (decode)          | false                       | 1                                    | yes          |
// +--------------------------------+-----------------------------+--------------------------------------+--------------+
// Notes:
// - Speculative sampling: model_id == 0 (target), model_id == 1 (draft)
// - Target verify uses context-style attention inputs but selects/replays CUDA
//   graphs by decode batch size.
// clang-format on

// Helper function for optimized tensor copy using async operations with current CUDA stream
void optimizedCopyAsync(const torch::Tensor& src, torch::Tensor& dst, size_t size) {
    if (!src.defined() || !dst.defined() || src.numel() <= 0) {
        return;
    }

    RTP_LLM_PROFILE_SCOPE("optimizedCopyAsync");

    void* stream = reinterpret_cast<void*>(cuda_graph::graphGetCurrentStream().stream());
    if (src.is_cuda() && dst.is_cuda()) {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::D2D, stream);
    } else if (!src.is_cuda() && !dst.is_cuda()) {
        std::memcpy(dst.data_ptr(), src.data_ptr(), size);
    } else if (src.is_cuda() && !dst.is_cuda()) {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::D2H, stream);
    } else {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::H2D, stream);
    }
}

namespace {

const torch::Tensor& resolveMtpDraftLmOutputIndexes(const PyModelInputs& inputs) {
    return (inputs.lm_output_indexes.defined() && inputs.lm_output_indexes.numel() > 0) ?
               inputs.lm_output_indexes :
               inputs.attention_inputs.mtp_indexer_seed_rows;
}

bool isValidMtpDraftLmOutputIndexes(const torch::Tensor& src_indexes, int real_batch) {
    return src_indexes.defined() && src_indexes.is_cuda() && src_indexes.scalar_type() == torch::kInt32
           && src_indexes.is_contiguous() && src_indexes.dim() == 1 && src_indexes.numel() >= real_batch;
}

}  // namespace

// F2: stream-parameterized variant for the host-mirror metadata copies. The
// mirror copies run on a dedicated pool stream that only depends on the main
// stream's enqueue-time position (see prepareAttentionInputs), so the CPU
// work between enqueue and the consumer sync overlaps the prior GPU work
// instead of serializing behind its drain.
void optimizedCopyAsyncOn(const cuda_graph::GraphStream& mirror_stream,
                          const torch::Tensor&          src,
                          torch::Tensor&                dst,
                          size_t                        size) {
    if (!src.defined() || !dst.defined() || src.numel() <= 0) {
        return;
    }

    RTP_LLM_PROFILE_SCOPE("optimizedCopyAsyncOn(mirror)");

    void* stream = reinterpret_cast<void*>(mirror_stream.stream());
    if (src.is_cuda() && dst.is_cuda()) {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::D2D, stream);
    } else if (!src.is_cuda() && !dst.is_cuda()) {
        std::memcpy(dst.data_ptr(), src.data_ptr(), size);
    } else if (src.is_cuda() && !dst.is_cuda()) {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::D2H, stream);
    } else {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::H2D, stream);
    }
}

namespace {

// F2: RAII guard so switching to the mirror copy stream for PyTorch copy_
// can never leak the stream back onto the caller's thread on exception.
struct ScopedGraphStream {
    cuda_graph::GraphStream saved_stream;
    explicit ScopedGraphStream(const cuda_graph::GraphStream& target_stream):
        saved_stream(cuda_graph::graphGetCurrentStream()) {
        cuda_graph::graphSetCurrentStream(target_stream);
    }
    ~ScopedGraphStream() {
        cuda_graph::graphSetCurrentStream(saved_stream);
    }
    ScopedGraphStream(const ScopedGraphStream&)            = delete;
    ScopedGraphStream& operator=(const ScopedGraphStream&) = delete;
};

// F5: zero contiguous CPU host tensors directly via std::memset (~10 us) rather
// than going through ATen TensorIterator + OpenMP dispatch (~1.6 ms/call).
inline void zeroHostTensorFast(torch::Tensor& t) {
    if (!t.defined() || t.numel() <= 0) {
        return;
    }
    if (!t.is_cuda() && t.is_contiguous()) {
        std::memset(t.data_ptr(), 0, t.nbytes());
    } else {
        t.zero_();
    }
}

// F5: fill a contiguous 1D host int32 slice directly via std::fill_n to avoid
// per-step ATen fill_ dispatch overhead on padding-tail metadata resets.
inline void fillHostInt32Slice(torch::Tensor& t, int64_t start, int64_t end, int32_t value) {
    if (!t.defined() || t.dim() < 1) {
        return;
    }
    const int64_t clamped_start = std::max<int64_t>(0, start);
    const int64_t clamped_end   = std::min<int64_t>(t.size(0), end);
    if (clamped_start >= clamped_end) {
        return;
    }
    if (!t.is_cuda() && t.dim() == 1 && t.scalar_type() == torch::kInt32 && t.is_contiguous()) {
        auto* ptr = t.data_ptr<int32_t>();
        std::fill_n(ptr + clamped_start, clamped_end - clamped_start, value);
    } else {
        t.slice(0, clamped_start, clamped_end).fill_(value);
    }
}

}  // namespace

void CudaGraphRunner::prepareInputs(const PyModelInputs& inputs, CudaGraphState& state) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputs");
    prepareInputData(inputs, state);
    prepareAttentionInputs(inputs, state, /*skip_forward_event_sync=*/true);
}

void CudaGraphRunner::prepareInputData(const PyModelInputs& inputs, CudaGraphState& state) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputData");
    const int64_t graph_idx       = getGraphKey(state);
    auto&         py_model_inputs = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    const int token_num       = is_prefill_cuda_graph_mode_ ? state.current_seq_len : inputs.input_ids.size(0);

    RTP_LLM_CHECK_WITH_INFO(token_num <= py_model_inputs.input_ids.numel(),
                            "input_ids exceed selected CUDA graph capacity: %d > %ld",
                            token_num,
                            py_model_inputs.input_ids.numel());
    optimizedCopyAsync(inputs.input_ids, py_model_inputs.input_ids, token_num * sizeof(int));
    if (isMtpDraftPrefillCudaGraph() && post_forward_logits_fn_) {
        auto& dst_indexes = py_model_inputs.lm_output_indexes;
        if (dst_indexes.defined() && dst_indexes.numel() > 0) {
            const int   selected_batch = static_cast<int>(dst_indexes.numel());
            const int   real_batch     = state.current_batch_size;
            const auto& src_indexes    = resolveMtpDraftLmOutputIndexes(inputs);
            RTP_LLM_CHECK_WITH_INFO(isValidMtpDraftLmOutputIndexes(src_indexes, real_batch),
                                    "MTP draft prefill CUDA graph requires contiguous CUDA int32 "
                                    "lm_output_indexes with >= %d elements",
                                    real_batch);
            optimizedCopyAsync(src_indexes, dst_indexes, static_cast<size_t>(real_batch) * sizeof(int32_t));
            if (real_batch < selected_batch) {
                dst_indexes.slice(0, real_batch, selected_batch).zero_();
            }
        }
    }
    if (engram_window_size_ > 0) {
        RTP_LLM_CHECK_WITH_INFO(inputs.engram_token_windows.defined() && inputs.engram_token_windows.dim() == 2
                                    && inputs.engram_token_windows.size(0) == token_num
                                    && inputs.engram_token_windows.size(1) == engram_window_size_,
                                "invalid Engram graph history");
        py_model_inputs.engram_token_windows.fill_(-1);
        optimizedCopyAsync(inputs.engram_token_windows,
                           py_model_inputs.engram_token_windows,
                           token_num * engram_window_size_ * sizeof(int32_t));
    }
    if (isGenerationPrefillCudaGraph() && token_num < state.graph_token_capacity) {
        py_model_inputs.input_ids.slice(0, token_num, state.graph_token_capacity)
            .fill_(generation_prefill_cuda_graph_pad_token_id_);
    }

    if (isGenerationPrefillCudaGraph()) {
        const auto copy_dynamic_bert_ids = [&](const torch::Tensor& src, torch::Tensor& dst, const char* name) {
            if (!dst.defined() || dst.numel() == 0) {
                return;
            }
            RTP_LLM_CHECK_WITH_INFO(src.defined() && src.is_cuda() && src.scalar_type() == torch::kInt32
                                        && src.is_contiguous() && src.dim() == 1 && src.numel() == token_num
                                        && dst.is_cuda() && dst.scalar_type() == torch::kInt32 && dst.is_contiguous()
                                        && dst.dim() == 1 && dst.numel() >= state.current_real_graph_seq_len,
                                    "%s must be contiguous CUDA int32 metadata with %d elements for prefill CUDA "
                                    "graph replay",
                                    name,
                                    token_num);
            optimizedCopyAsync(src, dst, static_cast<size_t>(token_num) * sizeof(int32_t));
            if (token_num < state.current_real_graph_seq_len) {
                dst.slice(0, token_num, state.current_real_graph_seq_len).zero_();
            }
        };
        copy_dynamic_bert_ids(inputs.bert_embedding_inputs.combo_position_ids,
                              py_model_inputs.bert_embedding_inputs.combo_position_ids,
                              "bert combo_position_ids");
        copy_dynamic_bert_ids(inputs.bert_embedding_inputs.combo_tokens_type_ids,
                              py_model_inputs.bert_embedding_inputs.combo_tokens_type_ids,
                              "bert combo_tokens_type_ids");
    }

    // check size and dtype. The copy below is a raw byte memcpy into the captured
    // buffer, so the row width must match exactly: a DSpARK draft graph rows are
    // len(target_layer_ids) * hidden_size wide while a plain MTP graph is
    // hc_mult * hidden_size, and a numel-only check would silently accept a
    // reshaped view of the wrong layout.
    // The generation-prefill graph starts from input_ids and performs its own
    // embedding lookup. input_hiddens is a decode/MTP input and must not create
    // either a validation dependency or a capture buffer for this graph role.
    if (!isGenerationPrefillCudaGraph() && inputs.input_hiddens.defined() && inputs.input_hiddens.numel() > 0) {
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.is_contiguous(),
                                "input_hiddens must be contiguous for the raw byte copy into the graph buffer");
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.dim() == 2 && py_model_inputs.input_hiddens.dim() == 2,
                                "input_hiddens must be rank 2, got input dim=%ld capture dim=%ld",
                                inputs.input_hiddens.dim(),
                                py_model_inputs.input_hiddens.dim());
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.size(1) == py_model_inputs.input_hiddens.size(1),
                                "input_hiddens row width mismatch: input=%ld capture=%ld",
                                inputs.input_hiddens.size(1),
                                py_model_inputs.input_hiddens.size(1));
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.size(0) <= py_model_inputs.input_hiddens.size(0),
                                "input_hiddens row count exceeds graph capacity: input=%ld capture=%ld",
                                inputs.input_hiddens.size(0),
                                py_model_inputs.input_hiddens.size(0));
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.dtype() == py_model_inputs.input_hiddens.dtype(),
                                "input_hiddens dtype mismatch: %s != %s",
                                inputs.input_hiddens.dtype().name(),
                                py_model_inputs.input_hiddens.dtype().name());
        optimizedCopyAsync(inputs.input_hiddens,
                           py_model_inputs.input_hiddens,
                           inputs.input_hiddens.numel() * inputs.input_hiddens.element_size());
    }
}

void CudaGraphRunner::prepareAttentionInputs(const PyModelInputs& inputs,
                                             CudaGraphState&      state,
                                             bool                 skip_forward_event_sync) {
    // Captured buffers are created under InferenceMode in initCapture(). Keep
    // preparation self-contained so callers cannot accidentally mutate an
    // inference tensor from normal autograd mode (which PyTorch rejects).
    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs");
    PreparedAttentionInputsGuard prepared_guard(prepared_attention_inputs_);
    prepared_graph_key_ = -1;
    // 1. non spec cuda graph:
    // is_prefill_cuda_graph_mode_ is set true only when use embedding model
    // 2. spec cuda graph:
    // 2.1 spec hold target model and draft model. when the user prompt first comes in, the target model
    // adn draft model will do real "prefill forward". And for this phase, we don't support cuda graph
    // 2.2 after real "prefill forward", it is consisted of three parts:
    // 2.2.1 target model score(verfiy)
    // 2.2.2 draft model do first forward (input is from 2.2.1)
    // 2.2.3 draft model do auto-agressive forward
    // for now we only support 2.2.1 and 2.2.3 in deocode cuda graph, and 2.2.2 will be support in prefill cuda graph.

    const int64_t graph_idx = getGraphKey(state);
    auto&      py_model_inputs_ = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    auto       attn_pyobj       = graph_instances_[graph_idx].mem_hold_.attn_pyobj_;
    const bool need_host_mirrors = graph_instances_[graph_idx].mem_hold_.requires_host_mirrors_
                                   || !py_after_replay_method_.is_none() || isGenerationPrefillCudaGraph()
                                   || isEmbeddingStylePrefillCudaGraph();

    if (isGenerationPrefillCudaGraph()) {
        // Generation-prefill owns its host metadata lifetime: wait for both
        // staging copies and the preceding replay before CPU mutation. This
        // role does not use the legacy asynchronous replay-preparation opt-out.
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(generation_prefill_wait_staging_event)");
            generation_prefill_prepare_event_.synchronize();
        }
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(generation_prefill_wait_forward_event)");
            forward_event_.synchronize();
        }
    } else if (need_host_mirrors || isEmbeddingStylePrefillCudaGraph()
               || (skip_forward_event_sync && !streamAsyncReplayPrepEnabled())) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(wait_forward_event)");
        forward_event_.synchronize();
    } else if (!skip_forward_event_sync) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(block_forward_event)");
        forward_event_.block(cuda_graph::graphGetCurrentStream());
    }

    struct GenerationPrefillPrepareCompletionGuard {
        std::atomic<bool>& prepared;
        torch::Event*      staging_event;
        bool               committed = false;

        ~GenerationPrefillPrepareCompletionGuard() noexcept {
            if (staging_event == nullptr) {
                return;
            }
            bool recorded = false;
            try {
                staging_event->record(cuda_graph::graphGetCurrentStream());
                recorded = true;
            } catch (...) {
                RTP_LLM_LOG_ERROR("failed to record generation-prefill CUDA graph preparation staging event");
            }
            if (!committed || !recorded) {
                prepared.store(false, std::memory_order_release);
            }
        }
    } completion_guard{prepared_attention_inputs_,
                       isGenerationPrefillCudaGraph() ? &generation_prefill_prepare_event_ : nullptr};
    const bool has_tagged_cache = !inputs.attention_inputs_by_tag.empty();
    const int  selected_graph_batch_size =
        is_prefill_cuda_graph_mode_ ? static_cast<int>(py_model_inputs_.attention_inputs.input_lengths.numel()) :
                                       state.current_real_graph_bs;
    const bool has_padded_rows = state.current_batch_size < selected_graph_batch_size;

    // These values are ordinary host scalars, not captured tensor storage. A
    // replay can keep the same graph shape while prefix reuse changes the total
    // KV length, so refresh them for every cache group before replanning. Dummy
    // graph rows are an implementation detail and must not contribute to the
    // request-level totals.
    py_model_inputs_.attention_inputs.context_total_kv_length = inputs.attention_inputs.context_total_kv_length;
    py_model_inputs_.attention_inputs.total_tokens            = inputs.attention_inputs.total_tokens;
    for (auto& [tag, tagged_inputs] : py_model_inputs_.attention_inputs_by_tag) {
        (void)tag;
        tagged_inputs.context_total_kv_length = inputs.attention_inputs.context_total_kv_length;
        tagged_inputs.total_tokens            = inputs.attention_inputs.total_tokens;
    }

    // Per-launch capacity contract: see fuse_copy_util.h sizing rationale.
    // Worst case here is ~8 contiguous + (1 + 2 * group_count) strided copies,
    // batched into one launch each. If new copies are added below — or if the
    // hybrid KV-cache group_count grows materially — re-check MAX_FUSED_*_COPIES.
    FusedD2DCopyParams     d2d_copies;
    FusedStridedCopyParams strided_d2d_copies;

    auto tryAddD2DCopy = [&d2d_copies](const torch::Tensor& src, torch::Tensor& dst, size_t bytes) {
        if (src.defined() && src.numel() > 0) {
            d2d_copies.add(src.data_ptr(), dst.data_ptr(), bytes);
        }
    };

    // Collect a strided 2D D2D copy: copies src[0..rows, 0..cols] into dst[0..rows, 0..cols]
    // where src and dst may have different column strides (copySmallerIntoLarger semantics).
    // For 2D CUDA row-contiguous block tables, folds full dst tail/row zero-padding into
    // the same launch to eliminate separate fused_fill zero writes on large block tables.
    // For 1D tensors, falls back to a contiguous D2D copy to avoid silent data loss.
    // Every captured seed row is consumed by index_select, including dummy
    // requests. A smaller prefill graph can have fewer TopK rows than the
    // previous replay, so stale tail indices are not necessarily in bounds.
    auto& seed_rows = py_model_inputs_.attention_inputs.mtp_indexer_seed_rows;
    if (has_padded_rows && seed_rows.defined() && seed_rows.numel() > 0) {
        seed_rows.slice(0, state.current_batch_size, selected_graph_batch_size).zero_();
    }
    tryAddD2DCopy(inputs.attention_inputs.mtp_indexer_seed_rows,
                  py_model_inputs_.attention_inputs.mtp_indexer_seed_rows,
                  state.current_batch_size * sizeof(int32_t));

    auto tryAddStridedD2DCopy = [&strided_d2d_copies, &d2d_copies](const torch::Tensor& src, torch::Tensor& dst) {
        if (!src.defined() || src.numel() <= 0)
            return;
        const auto geometry = blockTableCopyGeometry(src, dst);
        if (geometry.cols == 0) {
            return;
        }
        if (src.dim() < 2) {
            d2d_copies.add(src.data_ptr(), dst.data_ptr(), geometry.cols * src.element_size());
            return;
        }
        if (usesZeroPadBlockTableCopy(src, dst)) {
            strided_d2d_copies.addWithZeroPad(src.data_ptr(),
                                              dst.data_ptr(),
                                              geometry.rows,
                                              geometry.cols * src.element_size(),
                                              src.stride(0) * src.element_size(),
                                              dst.size(0),
                                              dst.size(1) * dst.element_size(),
                                              dst.stride(0) * dst.element_size());
            return;
        }
        strided_d2d_copies.add(src.data_ptr(),
                               dst.data_ptr(),
                               geometry.rows,
                               geometry.cols * src.element_size(),
                               src.stride(0) * src.element_size(),
                               dst.stride(0) * dst.element_size());
    };

    // Host block-table and length mirror refresh. Main's host pipeline guaranteed that
    // the pinned host mirrors reflect the current step before prepare_cuda_graph
    // runs (the host fillParams/plan paths read them). The source table or lengths
    // may be CUDA-resident even in the default host pipeline (e.g. the linear-attention
    // regather or the MTP device-state fast path), so a CUDA source becomes an
    // async D2H copy on a dedicated mirror stream that the consumer synchronize below
    // waits for; host sources keep main's synchronous memcpy without touching CUDA streams.
    bool mirror_stream_dep_recorded = false;
    bool pending_host_mirror_d2h    = false;

    // Drain any in-flight async D2H mirror transfers before stack unwind so a
    // failed step cannot leave PCIe DMA writing into reusable capture mirrors.
    struct PendingMirrorD2HGuard {
        bool&         pending;
        torch::Event& event;
        ~PendingMirrorD2HGuard() noexcept {
            if (pending) {
                try {
                    event.synchronize();
                } catch (...) {
                }
                pending = false;
            }
        }
    } pending_mirror_d2h_guard{pending_host_mirror_d2h, host_mirror_copy_event_};

    auto ensureMirrorStream = [&]() -> const cuda_graph::GraphStream& {
        if (!mirror_stream_dep_recorded) {
            mirror_dependency_event_.record(cuda_graph::graphGetCurrentStream());
            mirror_dependency_event_.block(mirror_stream_);
            mirror_stream_dep_recorded = true;
        }
        return mirror_stream_;
    };

    auto syncPendingHostMirrorD2H = [&]() {
        if (pending_host_mirror_d2h) {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(wait_host_mirror_d2h)");
            host_mirror_copy_event_.synchronize();
            pending_host_mirror_d2h = false;
        }
    };

    auto copyToHostMirror = [&](const torch::Tensor& src, torch::Tensor& dst, size_t size) {
        if (!src.defined() || !dst.defined() || src.numel() <= 0 || size == 0) {
            return;
        }
        if (src.is_cuda() && !dst.is_cuda()) {
            // F2: enqueue async D2H on the dedicated cached mirror stream (ordered
            // after main stream's snapshot at ensureMirrorStream()) so subsequent CPU
            // prep overlaps prior main-stream GPU work and PCIe DMA.
            const auto& ms = ensureMirrorStream();
            optimizedCopyAsyncOn(ms, src, dst, size);
            host_mirror_copy_event_.record(ms);
            pending_host_mirror_d2h = true;
        } else {
            optimizedCopyAsync(src, dst, size);
        }
    };

    auto stridedCopyHost = [&](const torch::Tensor& src, torch::Tensor& dst) {
        if (!dst.defined() || dst.is_cuda()) {
            return;
        }
        // F5: single contiguous memset clears every uncovered row and column in ~10 us
        // instead of 3+ separate ATen strided zero_/fill_ dispatches per step.
        // Safe before both CPU memcpy and async D2H because memset finishes on CPU
        // before any D2H is enqueued.
        zeroHostTensorFast(dst);
        if (!src.defined() || src.numel() <= 0) {
            return;
        }
        const auto geometry = blockTableCopyGeometry(src, dst);
        if (geometry.cols == 0) {
            return;
        }
        if (src.is_cuda()) {
            RTP_LLM_PROFILE_SCOPE("stridedCopyHost(D2H)");
            const auto& ms = ensureMirrorStream();
            if (src.dim() < 2) {
                if (src.is_contiguous() && dst.is_contiguous()) {
                    cuda_graph::graphMemcpyAsync(dst.data_ptr(),
                                                 src.data_ptr(),
                                                 geometry.cols * src.element_size(),
                                                 cuda_graph::GraphMemcpyKind::D2H,
                                                 ms.stream());
                } else {
                    ScopedGraphStream stream_guard(ms);
                    dst.view({-1})
                        .narrow(0, 0, geometry.cols)
                        .copy_(src.view({-1}).narrow(0, 0, geometry.cols), /*non_blocking=*/true);
                }
            } else {
                // F4: bypass ATen Tensor::copy_ (which allocates a pageable temp and
                // drains cudaMemcpyAsync synchronously whenever src/dst pitches differ)
                // by dispatching cudaMemcpy2DAsync / hipMemcpy2DAsync directly into
                // the pinned host mirror on mirror_stream_.
                const size_t row_bytes = static_cast<size_t>(geometry.cols) * src.element_size();
                if (src.dim() == 2 && dst.dim() == 2 && src.stride(1) == 1 && dst.stride(1) == 1) {
                    if (geometry.rows == 1) {
                        cuda_graph::graphMemcpyAsync(
                            dst.data_ptr(), src.data_ptr(), row_bytes, cuda_graph::GraphMemcpyKind::D2H, ms.stream());
                    } else if (src.stride(0) >= geometry.cols && dst.stride(0) >= geometry.cols) {
                        cuda_graph::graphMemcpy2DAsync(dst.data_ptr(),
                                                       static_cast<size_t>(dst.stride(0)) * dst.element_size(),
                                                       src.data_ptr(),
                                                       static_cast<size_t>(src.stride(0)) * src.element_size(),
                                                       row_bytes,
                                                       static_cast<size_t>(geometry.rows),
                                                       cuda_graph::GraphMemcpyKind::D2H,
                                                       ms.stream());
                    } else {
                        ScopedGraphStream stream_guard(ms);
                        dst.narrow(0, 0, geometry.rows)
                            .narrow(1, 0, geometry.cols)
                            .copy_(src.narrow(0, 0, geometry.rows).narrow(1, 0, geometry.cols), /*non_blocking=*/true);
                    }
                } else {
                    ScopedGraphStream stream_guard(ms);
                    dst.narrow(0, 0, geometry.rows)
                        .narrow(1, 0, geometry.cols)
                        .copy_(src.narrow(0, 0, geometry.rows).narrow(1, 0, geometry.cols), /*non_blocking=*/true);
                }
            }
            host_mirror_copy_event_.record(ms);
            pending_host_mirror_d2h = true;
            return;
        }
        RTP_LLM_PROFILE_SCOPE("stridedCopyHost");
        if (src.dim() < 2) {
            memcpy(dst.data_ptr(), src.data_ptr(), geometry.cols * src.element_size());
            return;
        }
        const size_t nrows      = geometry.rows;
        const size_t row_bytes  = geometry.cols * src.element_size();
        const size_t src_stride = src.stride(0) * src.element_size();
        const size_t dst_stride = dst.stride(0) * dst.element_size();
        const char*  src_ptr    = reinterpret_cast<const char*>(src.data_ptr());
        char*        dst_ptr    = reinterpret_cast<char*>(dst.data_ptr());
        for (size_t r = 0; r < nrows; ++r) {
            memcpy(dst_ptr + r * dst_stride, src_ptr + r * src_stride, row_bytes);
        }
    };

    // F2: Kick off length host-mirror D2H copies BEFORE fused_fill + D2D + CPU
    // block-table work when non-generation-prefill sources live on CUDA, so
    // PCIe D2H DMA runs concurrently with the CPU prep below. Note: CPU sources
    // stay in host_mirror_copy below (after D2D launch) to keep the fast GPU
    // launch order unchanged when lengths are already on host.
    bool length_mirrors_prefetched = false;
    if (need_host_mirrors && !isGenerationPrefillCudaGraph()
        && ((inputs.attention_inputs.cu_seqlens.defined() && inputs.attention_inputs.cu_seqlens.is_cuda())
            || (inputs.attention_inputs.input_lengths.defined() && inputs.attention_inputs.input_lengths.is_cuda())
            || (inputs.attention_inputs.prefix_lengths.defined() && inputs.attention_inputs.prefix_lengths.is_cuda())
            || (!is_prefill_cuda_graph_mode_ && inputs.attention_inputs.sequence_lengths.defined()
                && inputs.attention_inputs.sequence_lengths.is_cuda()))) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(prefetch_length_d2h)");
        copyToHostMirror(inputs.attention_inputs.cu_seqlens,
                         py_model_inputs_.attention_inputs.cu_seqlens,
                         (state.current_batch_size + 1) * sizeof(int));
        copyToHostMirror(inputs.attention_inputs.input_lengths,
                         py_model_inputs_.attention_inputs.input_lengths,
                         state.current_batch_size * sizeof(int));
        copyToHostMirror(inputs.attention_inputs.prefix_lengths,
                         py_model_inputs_.attention_inputs.prefix_lengths,
                         state.current_batch_size * sizeof(int));
        if (!is_prefill_cuda_graph_mode_) {
            copyToHostMirror(inputs.attention_inputs.sequence_lengths,
                             py_model_inputs_.attention_inputs.sequence_lengths,
                             state.current_batch_size * sizeof(int));
        }
        length_mirrors_prefetched = true;
    }

    // Clear stale device ranges in one launch before copying the live portions.
#if USING_CUDA || USING_ROCM
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(fused_fill)");
        CudaGraphPrepareFillParams fill_params;
        if (py_model_inputs_.attention_inputs.linear_replay) {
            auto& replay = *py_model_inputs_.attention_inputs.linear_replay;
            // The replay metadata copy below overwrites the live request slots.
            addCudaGraphPrepareFillRegion(
                fill_params, replay.slot_ids, state.current_batch_size, replay.slot_ids.numel(), -1);
        }
        if (!has_tagged_cache) {
            auto& dst_bt = py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device;
            if (!usesZeroPadBlockTableCopy(inputs.attention_inputs.kv_cache_kernel_block_id_device, dst_bt)) {
                addCudaGraphPrepareFillRegion(fill_params, dst_bt, 0, dst_bt.numel(), 0);
            }
        } else {
            for (auto& [tag, dst_inputs] : py_model_inputs_.attention_inputs_by_tag) {
                const auto src_it = inputs.attention_inputs_by_tag.find(tag);
                const bool handled_in_strided =
                    src_it != inputs.attention_inputs_by_tag.end()
                    && usesZeroPadBlockTableCopy(src_it->second.kv_cache_kernel_block_id_device,
                                                 dst_inputs.kv_cache_kernel_block_id_device);
                if (!handled_in_strided) {
                    addCudaGraphPrepareFillRegion(fill_params,
                                                  dst_inputs.kv_cache_kernel_block_id_device,
                                                  0,
                                                  dst_inputs.kv_cache_kernel_block_id_device.numel(),
                                                  0);
                }
            }
        }
        if (is_target_verify_ && has_padded_rows) {
            // Multi-token graphs capture a fixed number of Q/K/V rows per
            // batch. Their replay metadata must describe the same geometry:
            // KVCacheWriteOp consumes the static K/V tensor size and cannot
            // represent a zero-token tail. Execute rounded rows as deterministic
            // dummy requests against reserved cache block 0; their outputs are
            // discarded. This keeps attention, KV write and recurrent-state
            // kernels on one coherent contract after a batch shrinks.
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.prefix_lengths_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.input_lengths_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          num_tokens_per_bs_);
            addCudaGraphPrepareIotaRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_seqlens_device,
                                          state.current_batch_size + 1,
                                          selected_graph_batch_size + 1,
                                          state.seq_len_sum + num_tokens_per_bs_,
                                          num_tokens_per_bs_);
            addCudaGraphPrepareFillRegionFromDevice(fill_params,
                                                    py_model_inputs_.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size + 1,
                                                    selected_graph_batch_size + 1,
                                                    inputs.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size,
                                                    num_tokens_per_bs_,
                                                    num_tokens_per_bs_);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          num_tokens_per_bs_);
        } else if (is_prefill_cuda_graph_mode_ && !isGenerationPrefillCudaGraph()) {
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.prefix_lengths_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.input_lengths_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_seqlens_device,
                                          state.current_batch_size + 1,
                                          selected_graph_batch_size + 1,
                                          state.current_seq_len);
            addCudaGraphPrepareFillRegionFromDevice(fill_params,
                                                    py_model_inputs_.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size + 1,
                                                    selected_graph_batch_size + 1,
                                                    inputs.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size);
        } else if (has_padded_rows && !isGenerationPrefillCudaGraph()) {
            // Plain decode also captures one query per graph row. Point its
            // rounded rows at position 0 of reserved block 0.
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          1);
        }
        if (position_id_len_factor_ > 0) {
            const int64_t live_position_numel =
                static_cast<int64_t>(is_prefill_cuda_graph_mode_ ? state.current_seq_len : state.seq_len_sum)
                * position_id_len_factor_;
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.combo_position_ids,
                                          live_position_numel,
                                          py_model_inputs_.combo_position_ids.numel(),
                                          0);
        }
        // Static graph inputs outlive the requests occupying their rows. Clear
        // every uncovered token row before replay: attention masks make the
        // row logically empty, while dense/recurrent layers still execute over
        // the captured shape and must not observe a departed request's hidden
        // state. input_ids share the fused metadata fill below; hidden states
        // use PyTorch's native async memset for their actual dtype.
        const int64_t live_input_tokens = is_prefill_cuda_graph_mode_ ? state.current_seq_len : state.seq_len_sum;
        // Generation-prefill fills its token tail with the configured pad ID in
        // prepareInputData(); preserve that role-local value during metadata preparation.
        if (!isGenerationPrefillCudaGraph()) {
            addCudaGraphPrepareFillRegion(
                fill_params, py_model_inputs_.input_ids, live_input_tokens, py_model_inputs_.input_ids.numel(), 0);
        }
        if (py_model_inputs_.input_hiddens.defined() && py_model_inputs_.input_hiddens.dim() > 0
            && live_input_tokens < py_model_inputs_.input_hiddens.size(0)) {
            py_model_inputs_.input_hiddens
                .narrow(0, live_input_tokens, py_model_inputs_.input_hiddens.size(0) - live_input_tokens)
                .zero_();
        }
        invokeCudaGraphPrepareFill(fill_params, cuda_graph::graphGetCurrentStream().stream());
    }
#else
    if (!has_tagged_cache) {
        py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.fill_(0);
    } else {
        for (auto& [tag, dst_inputs] : py_model_inputs_.attention_inputs_by_tag) {
            (void)tag;
            dst_inputs.kv_cache_kernel_block_id_device.fill_(0);
        }
    }
    if (isGenerationPrefillCudaGraph() && position_id_len_factor_ > 0) {
        const int64_t active_position_ids = static_cast<int64_t>(state.current_seq_len) * position_id_len_factor_;
        py_model_inputs_.combo_position_ids.slice(0, active_position_ids, py_model_inputs_.combo_position_ids.numel())
            .zero_();
    }
#endif

    // F5: host mirror kv_cache_kernel_block_id clearing is handled inside stridedCopyHost()
    // via zeroHostTensorFast(dst); when has_tagged_cache==false and stridedCopyHost runs
    // below (line ~970), no duplicate pre-fill is needed. Keep the fallback zero only if
    // stridedCopyHost could be bypassed (none here: non-tagged always calls stridedCopyHost).

    // Graph kernels consume the group-local kernel block tables. Model-owned
    // state caches derive their page views from those same tables. Cache-store
    // operations run outside the graph on the original physical input tables.

    // input_ids / input_hiddens are handled by prepareInputData. They MUST NOT be touched here
    // because the async-prepare path (PyWrappedModel::prepareAttentionInputs) calls this with
    // undefined empty tensors for those slots, which would crash on element_size().

    if (!isGenerationPrefillCudaGraph()) {
        tryAddD2DCopy(inputs.attention_inputs.cu_seqlens_device,
                      py_model_inputs_.attention_inputs.cu_seqlens_device,
                      (state.current_batch_size + 1) * sizeof(int));
        tryAddD2DCopy(inputs.attention_inputs.cu_kv_seqlens_device,
                      py_model_inputs_.attention_inputs.cu_kv_seqlens_device,
                      (state.current_batch_size + 1) * sizeof(int));
        tryAddD2DCopy(inputs.attention_inputs.input_lengths_device,
                      py_model_inputs_.attention_inputs.input_lengths_device,
                      state.current_batch_size * sizeof(int));
        tryAddD2DCopy(inputs.attention_inputs.prefix_lengths_device,
                      py_model_inputs_.attention_inputs.prefix_lengths_device,
                      state.current_batch_size * sizeof(int));
    }
    if (!has_tagged_cache) {
        // Strided 2D D2D copy for the flat kernel block table.
        tryAddStridedD2DCopy(inputs.attention_inputs.kv_cache_kernel_block_id_device,
                             py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device);
    }

    if (inputs.attention_inputs.linear_replay) {
        const auto& source              = *inputs.attention_inputs.linear_replay;
        auto        source_tensors      = source.tensors();
        auto        destination_tensors = py_model_inputs_.attention_inputs.linear_replay->tensors();
        RTP_LLM_CHECK_WITH_INFO(source.slot_ids.numel() == state.current_batch_size,
                                "LINEAR replay request count does not match CUDA graph batch");
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            const auto& src = *source_tensors[i];
            auto&       dst = *destination_tensors[i];
            RTP_LLM_CHECK_WITH_INFO(src.defined() && src.is_cuda() && src.scalar_type() == dst.scalar_type()
                                        && src.dim() == dst.dim() && src.stride(src.dim() - 1) == 1,
                                    "LINEAR replay graph input has invalid dtype, device or stride");
            if (src.dim() == 2) {
                RTP_LLM_CHECK_WITH_INFO(src.size(0) == dst.size(0) && src.size(1) <= dst.size(1),
                                        "LINEAR replay group table exceeds graph capacity");
            } else {
                RTP_LLM_CHECK_WITH_INFO(src.numel() <= dst.numel(), "LINEAR replay input exceeds graph capacity");
            }
            tryAddStridedD2DCopy(src, dst);
        }
    }

    if (position_id_len_factor_ > 0) {
        size_t copy_numel = 0;
        RTP_LLM_CHECK_WITH_INFO(
            validateComboPositionIds(inputs, state, py_model_inputs_.combo_position_ids, copy_numel),
            "invalid combo_position_ids before CUDA graph replay: factor=%d, src_numel=%lld, dst_numel=%lld",
            position_id_len_factor_,
            inputs.combo_position_ids.defined() ? static_cast<long long>(inputs.combo_position_ids.numel()) : -1LL,
            py_model_inputs_.combo_position_ids.defined() ?
                static_cast<long long>(py_model_inputs_.combo_position_ids.numel()) :
                -1LL);
        tryAddD2DCopy(inputs.combo_position_ids,
                      py_model_inputs_.combo_position_ids,
                      copy_numel * inputs.combo_position_ids.element_size());
    }

    if (!is_prefill_cuda_graph_mode_) {
        // D2D copies — collected for single batched kernel launch
        tryAddD2DCopy(inputs.attention_inputs.sequence_lengths_plus_1_device,
                      py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device,
                      state.current_batch_size * sizeof(int));
        tryAddD2DCopy(inputs.attention_inputs.decode_cu_seqlens_device,
                      py_model_inputs_.attention_inputs.decode_cu_seqlens_device,
                      (state.current_batch_size + 1) * sizeof(int));
    } else if (!isGenerationPrefillCudaGraph()) {
        // Legacy embedding/MTP prefill keeps its BERT ID copies in attention
        // preparation. Generation-prefill refreshes them in prepareInputData().
        if (inputs.bert_embedding_inputs.position_encoding.numel() > 0) {
            tryAddD2DCopy(inputs.bert_embedding_inputs.combo_position_ids,
                          py_model_inputs_.bert_embedding_inputs.combo_position_ids,
                          state.current_seq_len * sizeof(int));
            tryAddD2DCopy(inputs.bert_embedding_inputs.combo_tokens_type_ids,
                          py_model_inputs_.bert_embedding_inputs.combo_tokens_type_ids,
                          state.current_seq_len * sizeof(int));
        }
    }

    // Multi-group cache: collect group-local block tables by stable topology tag.
    if (has_tagged_cache) {
        RTP_LLM_CHECK_WITH_INFO(inputs.attention_inputs_by_tag.size()
                                    == py_model_inputs_.attention_inputs_by_tag.size(),
                                "tagged attention input size mismatch");
        for (const auto& [tag, src_inputs] : inputs.attention_inputs_by_tag) {
            auto dst_it = py_model_inputs_.attention_inputs_by_tag.find(tag);
            RTP_LLM_CHECK_WITH_INFO(dst_it != py_model_inputs_.attention_inputs_by_tag.end(),
                                    "CUDA graph capture has no attention input for tag=%s",
                                    tag.c_str());
            auto& dst_inputs = dst_it->second;
            tryAddStridedD2DCopy(src_inputs.kv_cache_kernel_block_id_device,
                                 dst_inputs.kv_cache_kernel_block_id_device);
        }
    }

    // Launch ALL D2D copies (contiguous + strided) in two fused kernels
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(fused_d2d_copy)");
        fusedCopy(d2d_copies);
        fusedStridedCopy(strided_d2d_copies);
    }

    // NOTE: we do H2H after D2D copies to let GPU finish the D2D copies as soon as possible,
    // so that the GPU can start the kernel launch as soon as possible.

    if (need_host_mirrors) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(host_mirror_copy)");

        // H2H / mirror copies (common to both modes)
        if (!length_mirrors_prefetched) {
            if (!isGenerationPrefillCudaGraph()) {
                copyToHostMirror(inputs.attention_inputs.cu_seqlens,
                                 py_model_inputs_.attention_inputs.cu_seqlens,
                                 (state.current_batch_size + 1) * sizeof(int));
            }

            copyToHostMirror(inputs.attention_inputs.input_lengths,
                             py_model_inputs_.attention_inputs.input_lengths,
                             state.current_batch_size * sizeof(int));

            if (!isGenerationPrefillCudaGraph()) {
                copyToHostMirror(inputs.attention_inputs.prefix_lengths,
                                 py_model_inputs_.attention_inputs.prefix_lengths,
                                 state.current_batch_size * sizeof(int));
            }
        }

        if (!has_tagged_cache) {
            // Common H2H strided copies for kv_cache block tables (both decode & prefill)
            stridedCopyHost(inputs.attention_inputs.kv_cache_kernel_block_id,
                            py_model_inputs_.attention_inputs.kv_cache_kernel_block_id);
        }
        if (!is_prefill_cuda_graph_mode_) {
            if (!length_mirrors_prefetched) {
                copyToHostMirror(inputs.attention_inputs.sequence_lengths,
                                 py_model_inputs_.attention_inputs.sequence_lengths,
                                 state.current_batch_size * sizeof(int));
            }
            // When the live inputs carry no sequence_lengths at all (target verify
            // feeds the prefill attention path), nothing was copied above, so the
            // whole captured range - not just the padding tail - would otherwise
            // keep the capture-time max_seq_len values.
            const bool has_live_sequence_lengths = inputs.attention_inputs.sequence_lengths.defined()
                                                   && inputs.attention_inputs.sequence_lengths.numel() > 0;
            const int fill_start = has_live_sequence_lengths ? state.current_batch_size : 0;
            if (fill_start < selected_graph_batch_size) {
                // Drain in-flight length D2H before writing trailing tail elements so
                // CPU stores and PCIe DMA never share a 64-byte cache line.
                syncPendingHostMirrorD2H();
                fillHostInt32Slice(
                    py_model_inputs_.attention_inputs.sequence_lengths, fill_start, selected_graph_batch_size, 0);
            }
        } else {
            if (isGenerationPrefillCudaGraph()) {
                auto& captured_attn  = py_model_inputs_.attention_inputs;
                auto* input_lengths  = captured_attn.input_lengths.data_ptr<int32_t>();
                auto* prefix_lengths = captured_attn.prefix_lengths.data_ptr<int32_t>();
                auto* cu_seqlens     = captured_attn.cu_seqlens.data_ptr<int32_t>();
                auto* padding_offset = generation_prefill_cuda_graph_padding_offset_host_.data_ptr<int32_t>();

                std::fill_n(prefix_lengths, max_bs_, 0);
                RTP_LLM_CHECK_WITH_INFO(prepareGenerationPrefillCudaGraphReplayMetadata(
                                            input_lengths,
                                            captured_attn.input_lengths.numel(),
                                            cu_seqlens,
                                            captured_attn.cu_seqlens.numel(),
                                            padding_offset,
                                            generation_prefill_cuda_graph_padding_offset_host_.numel(),
                                            state.current_batch_size,
                                            generation_prefill_cuda_graph_max_requests_,
                                            state.real_token_count,
                                            state.graph_token_capacity),
                                        "generation prefill CUDA graph replay metadata is inconsistent");

                optimizedCopyAsync(
                    captured_attn.input_lengths, captured_attn.input_lengths_device, max_bs_ * sizeof(int32_t));
                optimizedCopyAsync(
                    captured_attn.prefix_lengths, captured_attn.prefix_lengths_device, max_bs_ * sizeof(int32_t));
                optimizedCopyAsync(
                    captured_attn.cu_seqlens, captured_attn.cu_seqlens_device, (max_bs_ + 1) * sizeof(int32_t));
                optimizedCopyAsync(
                    captured_attn.cu_seqlens, captured_attn.cu_kv_seqlens_device, (max_bs_ + 1) * sizeof(int32_t));
                optimizedCopyAsync(generation_prefill_cuda_graph_padding_offset_host_,
                                   captured_attn.padding_offset,
                                   state.graph_token_capacity * sizeof(int32_t));
                captured_attn.context_total_kv_length = state.graph_token_capacity;
            } else {
                if (isEmbeddingStylePrefillCudaGraph()) {
                    // This loop consumes input_lengths on the CPU. When the live tensor is
                    // CUDA-resident (e.g. tests or device-side metadata pipelines), reading its
                    // data_ptr on the host is invalid; use the host-pinned capture mirror filled
                    // by the async D2H copy above and wait for that copy to land first.
                    const bool live_input_lengths_on_cuda = inputs.attention_inputs.input_lengths.is_cuda();
                    if (live_input_lengths_on_cuda) {
                        syncPendingHostMirrorD2H();
                    }
                    const auto& input_lengths_host = live_input_lengths_on_cuda ?
                                                         py_model_inputs_.attention_inputs.input_lengths :
                                                         inputs.attention_inputs.input_lengths;
                    auto*       input_lengths      = input_lengths_host.data_ptr<int32_t>();
                    auto*       padding_offset = py_model_inputs_.attention_inputs.padding_offset.data_ptr<int32_t>();
                    auto*       cu_seqlens     = py_model_inputs_.attention_inputs.cu_seqlens.data_ptr<int32_t>();
                    cu_seqlens[0]              = 0;
                    int cumulative_padding     = 0;
                    int token_idx              = 0;
                    for (int batch_idx = 0; batch_idx < state.current_batch_size; ++batch_idx) {
                        const int input_length = input_lengths[batch_idx];
                        std::fill_n(padding_offset + token_idx, input_length, cumulative_padding);
                        token_idx += input_length;
                        cu_seqlens[batch_idx + 1] = token_idx;
                        cumulative_padding += state.current_real_graph_seq_len - input_length;
                    }
                } else {
                    copyToHostMirror(inputs.attention_inputs.padding_offset,
                                     py_model_inputs_.attention_inputs.padding_offset,
                                     state.current_seq_len * sizeof(int));
                }
            }
        }

        // Multi-group cache: H2H strided copies for group-local block tables.
        if (has_tagged_cache) {
            for (const auto& [tag, src_inputs] : inputs.attention_inputs_by_tag) {
                auto& dst_inputs = py_model_inputs_.attention_inputs_by_tag.at(tag);
                stridedCopyHost(src_inputs.kv_cache_kernel_block_id, dst_inputs.kv_cache_kernel_block_id);
            }
        }
    }

    if (py_model_inputs_.attention_inputs.prefill_cuda_graph_copy_params) {
        // Keep the scalar on device so captured copy kernels never dereference
        // mutable pinned-host staging. This is shared by embedding prefill,
        // generation prefill, and prefill-shaped target-verify graphs.
        py_model_inputs_.attention_inputs.prefill_cuda_graph_copy_params->cuda_graph_prefill_batch_size.fill_(
            isGenerationPrefillCudaGraph() ? static_cast<int>(max_bs_) : state.current_batch_size);
    }

    if (isGenerationPrefillCudaGraph()) {
        auto install_dummy_rows = [&](PyAttentionInputs& attn_inputs) {
            // Block 0 is permanently reserved by BlockPool. Keep every unused
            // request row, including the positive-length padding sentinel,
            // mapped to that dummy page. Real request rows were copied above.
            attn_inputs.kv_cache_kernel_block_id.slice(0, state.current_batch_size, max_bs_).zero_();
        };
        if (has_tagged_cache) {
            for (const auto& tag : kv_cache_group_tags_) {
                install_dummy_rows(py_model_inputs_.attention_inputs_by_tag.at(tag));
            }
        } else {
            install_dummy_rows(py_model_inputs_.attention_inputs);
        }
    }

    auto fillCumulativeDummyRows = [](torch::Tensor& tensor,
                                      int            live_batch_size,
                                      int            graph_batch_size,
                                      int32_t        live_total,
                                      int32_t        tokens_per_row) {
        if (!tensor.defined() || tensor.numel() < graph_batch_size + 1 || tensor.is_cuda()
            || tensor.scalar_type() != torch::kInt32) {
            return;
        }
        auto* values = tensor.data_ptr<int32_t>();
        for (int row = live_batch_size + 1; row <= graph_batch_size; ++row) {
            values[row] = live_total + (row - live_batch_size) * tokens_per_row;
        }
    };

    // Keep the host mirrors consistent with the device-side replay contract.
    // CUDA/HIP device tails were already prepared by the single fused launch above.
    if (has_padded_rows && is_target_verify_) {
        if (need_host_mirrors) {
            syncPendingHostMirrorD2H();
            fillHostInt32Slice(py_model_inputs_.attention_inputs.prefix_lengths,
                               state.current_batch_size,
                               selected_graph_batch_size,
                               0);
            fillHostInt32Slice(py_model_inputs_.attention_inputs.input_lengths,
                               state.current_batch_size,
                               selected_graph_batch_size,
                               num_tokens_per_bs_);
            fillCumulativeDummyRows(py_model_inputs_.attention_inputs.cu_seqlens,
                                    state.current_batch_size,
                                    selected_graph_batch_size,
                                    state.seq_len_sum,
                                    num_tokens_per_bs_);
        }
#if !USING_CUDA && !USING_ROCM
        py_model_inputs_.attention_inputs.prefix_lengths_device
            .slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(0);
        py_model_inputs_.attention_inputs.input_lengths_device
            .slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(num_tokens_per_bs_);
        fillCumulativeDummyRows(py_model_inputs_.attention_inputs.cu_seqlens_device,
                                state.current_batch_size,
                                selected_graph_batch_size,
                                state.seq_len_sum,
                                num_tokens_per_bs_);
        fillCumulativeDummyRows(py_model_inputs_.attention_inputs.cu_kv_seqlens_device,
                                state.current_batch_size,
                                selected_graph_batch_size,
                                inputs.attention_inputs.context_total_kv_length,
                                num_tokens_per_bs_);
        py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device
            .slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(num_tokens_per_bs_);
#endif
    } else if (has_padded_rows && is_prefill_cuda_graph_mode_ && !isGenerationPrefillCudaGraph()) {
        if (need_host_mirrors) {
            syncPendingHostMirrorD2H();
            fillHostInt32Slice(py_model_inputs_.attention_inputs.prefix_lengths,
                               state.current_batch_size,
                               selected_graph_batch_size,
                               0);
            fillHostInt32Slice(py_model_inputs_.attention_inputs.input_lengths,
                               state.current_batch_size,
                               selected_graph_batch_size,
                               0);
            fillHostInt32Slice(py_model_inputs_.attention_inputs.cu_seqlens,
                               state.current_batch_size + 1,
                               selected_graph_batch_size + 1,
                               state.current_seq_len);
        }
#if !USING_CUDA && !USING_ROCM
        py_model_inputs_.attention_inputs.prefix_lengths_device
            .slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(0);
        py_model_inputs_.attention_inputs.input_lengths_device
            .slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(0);
        py_model_inputs_.attention_inputs.cu_seqlens_device
            .slice(0, state.current_batch_size + 1, selected_graph_batch_size + 1)
            .fill_(state.current_seq_len);
        py_model_inputs_.attention_inputs.cu_kv_seqlens_device
            .slice(0, state.current_batch_size + 1, selected_graph_batch_size + 1)
            .fill_(inputs.attention_inputs.context_total_kv_length);
#endif
    }

    // launch prepare_cuda_graph when attention inputs are ready.
    // GIL is required: this function may be invoked from an AsyncRunner worker thread
    // (MtpExecutor::decodeStep) and from the engine main thread (PyWrappedModel::forward),
    // neither of which holds the GIL on entry. pybind11's attr() and call operator construct
    // a Python args tuple via PyTuple_New, which segfaults without the GIL.
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(prepare_cuda_graph)");
        // Wait for any remaining async D2H metadata copies above so the CPU-side
        // fill/plan paths inside prepare_cuda_graph read this step's values
        // instead of the previous step's.
        syncPendingHostMirrorD2H();
        py::gil_scoped_acquire gil;
        callPrepareCudaGraph(attn_pyobj, py_model_inputs_);
    }
    prepared_graph_key_ = graph_idx;
    prepared_guard.commit();
    completion_guard.committed = true;
}

void CudaGraphRunner::updateKVCacheKernelBlockId(const PyModelInputs& inputs, CudaGraphState& state) {
    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.updateKVCacheKernelBlockId");
    const int64_t graph_idx = getGraphKey(state);
    if (!prepared_attention_inputs_.load(std::memory_order_acquire) || prepared_graph_key_ != graph_idx) {
        prepareAttentionInputs(inputs, state, /*skip_forward_event_sync=*/true);
        return;
    }
    auto& py_model_inputs = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;

    FusedD2DCopyParams     d2d_copies;
    FusedStridedCopyParams strided_d2d_copies;
    auto add_block_table = [&d2d_copies, &strided_d2d_copies](const torch::Tensor& src, torch::Tensor& dst) {
        if (!src.defined() || src.numel() == 0) {
            return;
        }
        const auto geometry = blockTableCopyGeometry(src, dst);
        if (geometry.cols == 0) {
            return;
        }
        if (src.dim() < 2) {
            d2d_copies.add(src.data_ptr(), dst.data_ptr(), geometry.cols * src.element_size());
            return;
        }
        if (usesZeroPadBlockTableCopy(src, dst)) {
            strided_d2d_copies.addWithZeroPad(src.data_ptr(),
                                              dst.data_ptr(),
                                              geometry.rows,
                                              geometry.cols * src.element_size(),
                                              src.stride(0) * src.element_size(),
                                              dst.size(0),
                                              dst.size(1) * dst.element_size(),
                                              dst.stride(0) * dst.element_size());
            return;
        }
        strided_d2d_copies.add(src.data_ptr(),
                               dst.data_ptr(),
                               geometry.rows,
                               geometry.cols * src.element_size(),
                               src.stride(0) * src.element_size(),
                               dst.stride(0) * dst.element_size());
    };

    if (inputs.attention_inputs_by_tag.empty()) {
        add_block_table(inputs.attention_inputs.kv_cache_kernel_block_id_device,
                        py_model_inputs.attention_inputs.kv_cache_kernel_block_id_device);
    } else {
        RTP_LLM_CHECK_WITH_INFO(inputs.attention_inputs_by_tag.size() == py_model_inputs.attention_inputs_by_tag.size(),
                                "tagged attention input size mismatch while refreshing CUDA graph block tables");
        for (const auto& [tag, src_inputs] : inputs.attention_inputs_by_tag) {
            auto dst_it = py_model_inputs.attention_inputs_by_tag.find(tag);
            RTP_LLM_CHECK_WITH_INFO(dst_it != py_model_inputs.attention_inputs_by_tag.end(),
                                    "CUDA graph capture has no attention input for tag=%s",
                                    tag.c_str());
            add_block_table(src_inputs.kv_cache_kernel_block_id_device, dst_it->second.kv_cache_kernel_block_id_device);
        }
    }
    fusedCopy(d2d_copies);
    fusedStridedCopy(strided_d2d_copies);
}

PyModelOutputs CudaGraphRunner::forward(const PyModelInputs& inputs, CudaGraphState& state) {
    c10::InferenceMode inference_guard(true);
    PyModelOutputs     outputs;
    last_replay_logits_.reset();
    last_replay_token_ids_.reset();
    last_replay_selected_hidden_.reset();

    struct PreparedFlagGuard {
        std::atomic<bool>& flag;
        int64_t&           prepared_key;
        ~PreparedFlagGuard() {
            prepared_key = -1;
            flag.store(false, std::memory_order_release);
        }
    } flag_guard{prepared_attention_inputs_, prepared_graph_key_};

    // decode or embedding model only
    RTP_LLM_LOG_DEBUG("Replay Start");
    const int64_t graph_key = getGraphKey(state);
    if (!prepared_attention_inputs_.load(std::memory_order_acquire) || prepared_graph_key_ != graph_key) {
        prepareInputs(inputs, state);
    } else {
        prepareInputData(inputs, state);
    }
    auto& mem_hold = graph_instances_[graph_key].mem_hold_;
    if (is_prefill_cuda_graph_mode_) {
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.forward(replayPrefill)");
            replayPrefill(state.current_real_graph_seq_len);
        }
        if (isGenerationPrefillCudaGraph()) {
            const uint64_t replay_count =
                generation_prefill_cuda_graph_replay_log_count_.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((replay_count & (replay_count - 1)) == 0) {
                RTP_LLM_LOG_INFO("generation prefill CUDA graph replay: requests=%d tokens=%d bucket=%d "
                                 "padding_tokens=%d replay_count=%llu",
                                 state.real_request_count,
                                 state.real_token_count,
                                 state.current_real_graph_seq_len,
                                 state.current_real_graph_seq_len - state.real_token_count,
                                 static_cast<unsigned long long>(replay_count));
            }
        }
        outputs.hidden_states = mem_hold.decoder_layer_hidden_states_.slice(0, 0, state.current_seq_len);
        if (mem_hold.mtp_target_hidden_states_.defined()) {
            outputs.mtp_target_hidden_states = mem_hold.mtp_target_hidden_states_.slice(0, 0, state.current_seq_len);
        }
        if (mem_hold.lm_head_logits_.defined()) {
            const int64_t logits_rows =
                (isMtpDraftPrefillCudaGraph() && mem_hold.py_model_inputs_.lm_output_indexes.defined()
                 && mem_hold.py_model_inputs_.lm_output_indexes.numel() > 0) ?
                    static_cast<int64_t>(state.current_batch_size) :
                    static_cast<int64_t>(state.current_seq_len);
            last_replay_logits_ = mem_hold.lm_head_logits_.slice(0, 0, logits_rows);
            if (mem_hold.lm_head_token_ids_.defined()) {
                last_replay_token_ids_ = mem_hold.lm_head_token_ids_.slice(0, 0, logits_rows);
            }
        }
        if (mem_hold.lm_head_selected_hidden_.defined()) {
            last_replay_selected_hidden_ = mem_hold.lm_head_selected_hidden_.slice(0, 0, state.current_batch_size);
        }
    } else {
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.forward(replayDecode)");
            replayDecode(state.current_real_graph_bs, state.current_real_graph_seq_len);
        }
        outputs.hidden_states = mem_hold.decoder_layer_hidden_states_.slice(0, 0, state.seq_len_sum);
        if (mem_hold.mtp_target_hidden_states_.defined()) {
            outputs.mtp_target_hidden_states = mem_hold.mtp_target_hidden_states_.slice(0, 0, state.seq_len_sum);
        }
        if (mem_hold.lm_head_logits_.defined()) {
            last_replay_logits_ = mem_hold.lm_head_logits_.slice(0, 0, state.seq_len_sum);
            if (mem_hold.lm_head_token_ids_.defined()) {
                last_replay_token_ids_ = mem_hold.lm_head_token_ids_.slice(0, 0, state.seq_len_sum);
            }
        }
    }
    // Protect replay storage even if a model bookkeeping callback fails.
    forward_event_.record(cuda_graph::graphGetCurrentStream());
    if (!py_after_replay_method_.is_none()) {
        py::gil_scoped_acquire gil;
        py_after_replay_method_(graph_key, mem_hold.py_model_inputs_);
    }
    RTP_LLM_LOG_DEBUG("Replay End");
    return outputs;
}

bool CudaGraphRunner::needsHostMirrorsForKey(int64_t graph_key) const {
    const auto it = graph_instances_.find(graph_key);
    if (it == graph_instances_.end()) {
        return true;
    }
    const auto& mem_hold = it->second.mem_hold_;
    return mem_hold.requires_host_mirrors_ || !py_after_replay_method_.is_none() || isGenerationPrefillCudaGraph()
           || isEmbeddingStylePrefillCudaGraph() || engram_window_size_ > 0;
}

int CudaGraphRunner::continuationSeqLenHeadroom(const PyModelInputs& inputs, const CudaGraphState& state) const {
    if (is_prefill_cuda_graph_mode_ || is_target_verify_ || decode_capture_buckets_.empty()) {
        return 0;
    }
    if (decode_capture_buckets_.size() <= 1) {
        return std::numeric_limits<int>::max();
    }
    const auto& seq_lens = inputs.attention_inputs.sequence_lengths;
    if (seq_lens.defined() && seq_lens.is_cuda()) {
        return std::numeric_limits<int>::max();
    }
    const int bs = state.current_batch_size;
    if (bs <= 0 || !seq_lens.defined() || seq_lens.is_cuda() || seq_lens.scalar_type() != torch::kInt32
        || !seq_lens.is_contiguous() || seq_lens.dim() != 1 || seq_lens.numel() < bs) {
        return 0;
    }
    const int32_t* ptr                = seq_lens.data_ptr<int32_t>();
    int            host_max_total_len = 0;
    for (int i = 0; i < bs; ++i) {
        host_max_total_len = std::max(host_max_total_len, ptr[i] + 1);
    }
    for (size_t i = 0; i < decode_capture_buckets_.size(); ++i) {
        if (host_max_total_len <= decode_capture_buckets_[i].seq_len) {
            if (decode_capture_buckets_[i].seq_len != state.current_real_graph_seq_len) {
                return 0;
            }
            return std::max(0, decode_capture_buckets_[i].seq_len - host_max_total_len);
        }
    }
    return 0;
}

PyModelOutputs CudaGraphRunner::continueDecodeStep(int64_t              graph_key,
                                                   int                  batch_size,
                                                   const torch::Tensor& token_ids,
                                                   const torch::Tensor& input_hiddens,
                                                   const torch::Tensor& combo_position_ids,
                                                   const torch::Tensor& sequence_lengths_cuda,
                                                   torch::Tensor&       out_logits) {
    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.continueDecodeStep");
    last_replay_logits_.reset();
    last_replay_token_ids_.reset();
    last_replay_selected_hidden_.reset();
    out_logits.reset();

    RTP_LLM_CHECK_WITH_INFO(!prepared_attention_inputs_.load(std::memory_order_acquire),
                            "continueDecodeStep cannot run while prepared_attention_inputs_ is active");

    const auto graph_it = graph_instances_.find(graph_key);
    RTP_LLM_CHECK_WITH_INFO(graph_it != graph_instances_.end() && graph_it->second.is_captured_,
                            "continueDecodeStep graph_key %lld is not captured",
                            static_cast<long long>(graph_key));
    RTP_LLM_CHECK_WITH_INFO(!needsHostMirrorsForKey(graph_key),
                            "continueDecodeStep graph_key %lld requires host mirrors or is ineligible",
                            static_cast<long long>(graph_key));

    auto& mem_hold        = graph_it->second.mem_hold_;
    auto& py_model_inputs = mem_hold.py_model_inputs_;

    RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && batch_size <= py_model_inputs.input_ids.numel(),
                            "continueDecodeStep invalid batch_size %d (capacity=%ld)",
                            batch_size,
                            py_model_inputs.input_ids.numel());
    RTP_LLM_CHECK_WITH_INFO(token_ids.defined() && token_ids.is_cuda() && token_ids.scalar_type() == torch::kInt32
                                && token_ids.is_contiguous() && token_ids.dim() == 1 && token_ids.numel() == batch_size,
                            "continueDecodeStep token_ids must be contiguous 1D CUDA int32 of size %d",
                            batch_size);
    RTP_LLM_CHECK_WITH_INFO(sequence_lengths_cuda.defined() && sequence_lengths_cuda.is_cuda()
                                && sequence_lengths_cuda.scalar_type() == torch::kInt32
                                && sequence_lengths_cuda.is_contiguous() && sequence_lengths_cuda.dim() == 1
                                && sequence_lengths_cuda.numel() == batch_size,
                            "continueDecodeStep sequence_lengths_cuda must be contiguous 1D CUDA int32 of size %d",
                            batch_size);

    FusedD2DCopyParams d2d_copies;
    d2d_copies.add(token_ids.data_ptr(),
                   py_model_inputs.input_ids.data_ptr(),
                   static_cast<size_t>(batch_size) * sizeof(int32_t));

    if (input_hiddens.defined() && input_hiddens.numel() > 0) {
        RTP_LLM_CHECK_WITH_INFO(input_hiddens.is_cuda() && input_hiddens.is_contiguous() && input_hiddens.dim() == 2
                                    && input_hiddens.size(0) == batch_size && py_model_inputs.input_hiddens.defined()
                                    && py_model_inputs.input_hiddens.is_cuda()
                                    && py_model_inputs.input_hiddens.dim() == 2
                                    && input_hiddens.size(1) == py_model_inputs.input_hiddens.size(1)
                                    && input_hiddens.size(0) <= py_model_inputs.input_hiddens.size(0)
                                    && input_hiddens.dtype() == py_model_inputs.input_hiddens.dtype(),
                                "continueDecodeStep input_hiddens shape/dtype/device mismatch");
        d2d_copies.add(input_hiddens.data_ptr(),
                       py_model_inputs.input_hiddens.data_ptr(),
                       static_cast<size_t>(input_hiddens.numel()) * input_hiddens.element_size());
    }

    if (position_id_len_factor_ > 0) {
        size_t pos_copy_numel = 0;
        RTP_LLM_CHECK_WITH_INFO(validateComboPositionIdsForReplay(position_id_len_factor_,
                                                                  batch_size,
                                                                  combo_position_ids,
                                                                  py_model_inputs.combo_position_ids,
                                                                  pos_copy_numel)
                                    && static_cast<size_t>(combo_position_ids.numel()) == pos_copy_numel,
                                "continueDecodeStep combo_position_ids validation failed: factor=%d, batch_size=%d",
                                position_id_len_factor_,
                                batch_size);
        d2d_copies.add(combo_position_ids.data_ptr(),
                       py_model_inputs.combo_position_ids.data_ptr(),
                       pos_copy_numel * combo_position_ids.element_size());
    }

    if (mem_hold.direct_continuation_ready_) {
        const size_t seq_bytes = static_cast<size_t>(batch_size) * sizeof(int32_t);
        for (const auto& rope_buf : mem_hold.direct_rope_seq_lens_buffers_) {
            if (d2d_copies.num_copies >= MAX_FUSED_D2D_COPIES) {
                fusedCopy(d2d_copies);
                d2d_copies.clear();
            }
            d2d_copies.add(sequence_lengths_cuda.data_ptr(), rope_buf.data_ptr(), seq_bytes);
        }
    }

    fusedCopy(d2d_copies);

    RTP_LLM_CHECK_WITH_INFO(py_model_inputs.attention_inputs.sequence_lengths_plus_1_device.defined()
                                && py_model_inputs.attention_inputs.sequence_lengths_plus_1_device.is_cuda()
                                && py_model_inputs.attention_inputs.sequence_lengths_plus_1_device.numel() >= batch_size,
                            "continueDecodeStep missing captured sequence_lengths_plus_1_device");
    auto dst_seq_plus_1 = py_model_inputs.attention_inputs.sequence_lengths_plus_1_device.narrow(0, 0, batch_size);
    at::add_out(dst_seq_plus_1, sequence_lengths_cuda, 1);

    if (mem_hold.direct_continuation_ready_) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.continueDecodeStep(direct_replay)");
        FusedD2DCopyParams fmha_copies;
        const size_t       seq_bytes = static_cast<size_t>(batch_size) * sizeof(int32_t);
        for (const auto& fmha_buf : mem_hold.direct_fmha_seq_lens_buffers_) {
            if (fmha_copies.num_copies >= MAX_FUSED_D2D_COPIES) {
                fusedCopy(fmha_copies);
                fmha_copies.clear();
            }
            fmha_copies.add(dst_seq_plus_1.data_ptr(), fmha_buf.data_ptr(), seq_bytes);
        }
        if (fmha_copies.num_copies > 0) {
            fusedCopy(fmha_copies);
        }
        replayGraph(graph_key);
    } else {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.continueDecodeStep(prepare_and_replay)");
        py::gil_scoped_acquire gil;
        callPrepareCudaGraph(mem_hold.attn_pyobj_, py_model_inputs);
        replayGraph(graph_key);
    }

    forward_event_.record(cuda_graph::graphGetCurrentStream());

    PyModelOutputs outputs;
    outputs.hidden_states = mem_hold.decoder_layer_hidden_states_.slice(0, 0, batch_size);
    if (mem_hold.mtp_target_hidden_states_.defined()) {
        outputs.mtp_target_hidden_states = mem_hold.mtp_target_hidden_states_.slice(0, 0, batch_size);
    }
    if (mem_hold.lm_head_logits_.defined()) {
        last_replay_logits_ = mem_hold.lm_head_logits_.slice(0, 0, batch_size);
        out_logits          = last_replay_logits_;
        if (mem_hold.lm_head_token_ids_.defined()) {
            last_replay_token_ids_ = mem_hold.lm_head_token_ids_.slice(0, 0, batch_size);
        }
    }
    return outputs;
}

bool CudaGraphRunner::selectDecodeGraphKeyForBatch(
    int                                                       batch_size,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    int&                                                      out_real_graph_bs,
    int64_t&                                                  out_graph_key) const {
    if (batch_size <= 0 || capture_range_.empty() || decode_capture_buckets_.empty()) {
        return false;
    }
    const auto bs_it = std::lower_bound(capture_range_.begin(), capture_range_.end(), batch_size);
    if (bs_it == capture_range_.end()) {
        return false;
    }
    out_real_graph_bs = *bs_it;

    int bucket_idx = 0;
    if (decode_capture_buckets_.size() > 1) {
        int64_t live_block_width = -1;
        for (const auto& [tag, bt] : block_tables_by_tag) {
            (void)tag;
            if (bt.defined() && bt.dim() == 2) {
                live_block_width = std::max<int64_t>(live_block_width, bt.size(1));
            }
        }
        bucket_idx = static_cast<int>(decode_capture_buckets_.size()) - 1;
        if (live_block_width > 0) {
            for (size_t i = 0; i + 1 < decode_capture_buckets_.size(); ++i) {
                if (live_block_width <= decode_capture_buckets_[i].selection_block_width) {
                    bucket_idx = static_cast<int>(i);
                    break;
                }
            }
        }
    }
    const int real_seq_len = decode_capture_buckets_[bucket_idx].seq_len;
    out_graph_key          = decodeGraphKey(out_real_graph_bs, real_seq_len);
    return true;
}

bool CudaGraphRunner::selectDraftPrefillGraphKeyForTokens(int      batch_size,
                                                          int      tokens_per_bs,
                                                          int64_t& out_graph_key) const {
    if (batch_size <= 0 || tokens_per_bs <= 0 || capture_range_.empty()) {
        return false;
    }
    const int64_t required_tokens = static_cast<int64_t>(batch_size) * tokens_per_bs;
    if (required_tokens <= 0 || required_tokens > std::numeric_limits<int>::max()) {
        return false;
    }
    const auto it = std::lower_bound(capture_range_.begin(), capture_range_.end(), static_cast<int>(required_tokens));
    if (it == capture_range_.end()) {
        return false;
    }
    out_graph_key = static_cast<int64_t>(*it);
    return true;
}

bool CudaGraphRunner::hasDirectTargetVerifyReady(int batch_size, int tokens_per_bs) const {
#if !USING_CUDA
    (void)batch_size;
    (void)tokens_per_bs;
    return false;
#else
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || !is_target_verify_ || linear_replay_group_count_ > 0
        || tokens_per_bs <= 0 || num_tokens_per_bs_ != tokens_per_bs || engram_window_size_ > 0
        || !py_after_replay_method_.is_none() || batch_size <= 0 || capture_range_.empty()
        || decode_capture_buckets_.empty()) {
        return false;
    }
    const auto bs_it = std::lower_bound(capture_range_.begin(), capture_range_.end(), batch_size);
    if (bs_it == capture_range_.end()) {
        return false;
    }
    const int real_graph_bs = *bs_it;
    for (const auto& bucket : decode_capture_buckets_) {
        const int64_t graph_key = decodeGraphKey(real_graph_bs, bucket.seq_len);
        const auto    graph_it  = graph_instances_.find(graph_key);
        if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_ || needsHostMirrorsForKey(graph_key)) {
            return false;
        }
        const auto& cache = graph_it->second.mem_hold_.direct_multi_token_cache_;
        if (!cache.ready || cache.is_draft_extend || cache.captured_bs != real_graph_bs
            || cache.tokens_per_bs != tokens_per_bs) {
            return false;
        }
    }
    return true;
#endif
}

bool CudaGraphRunner::hasDirectDraftPrefillReady(int batch_size, int tokens_per_bs) const {
#if !USING_CUDA
    (void)batch_size;
    (void)tokens_per_bs;
    return false;
#else
    if (!enable_cuda_graph_ || !isMtpDraftPrefillCudaGraph() || isGenerationPrefillCudaGraph()
        || isEmbeddingStylePrefillCudaGraph() || tokens_per_bs <= 0 || num_tokens_per_bs_ != tokens_per_bs
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none() || !post_forward_logits_fn_) {
        return false;
    }
    int64_t graph_key = 0;
    if (!selectDraftPrefillGraphKeyForTokens(batch_size, tokens_per_bs, graph_key)) {
        return false;
    }
    const auto graph_it = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_ || needsHostMirrorsForKey(graph_key)) {
        return false;
    }
    const auto& cache       = graph_it->second.mem_hold_.direct_multi_token_cache_;
    const int64_t live_tokens = static_cast<int64_t>(batch_size) * tokens_per_bs;
    return cache.ready && cache.is_draft_extend && cache.has_lm_output_indexes && cache.tokens_per_bs == tokens_per_bs
           && batch_size <= cache.captured_bs && live_tokens <= cache.cap_input_ids;
#endif
}

bool CudaGraphRunner::hasTargetVerifyGraphCaptured(int batch_size, int tokens_per_bs) const {
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || !is_target_verify_ || tokens_per_bs <= 0
        || num_tokens_per_bs_ != tokens_per_bs || batch_size <= 0 || capture_range_.empty()
        || decode_capture_buckets_.empty()) {
        return false;
    }
    const auto bs_it = std::lower_bound(capture_range_.begin(), capture_range_.end(), batch_size);
    if (bs_it == capture_range_.end()) {
        return false;
    }
    const int real_graph_bs = *bs_it;
    for (const auto& bucket : decode_capture_buckets_) {
        const int64_t graph_key = decodeGraphKey(real_graph_bs, bucket.seq_len);
        const auto    graph_it  = graph_instances_.find(graph_key);
        if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_) {
            return false;
        }
    }
    return true;
}

bool CudaGraphRunner::hasDraftPrefillGraphCaptured(int batch_size, int tokens_per_bs) const {
    if (!enable_cuda_graph_ || !isMtpDraftPrefillCudaGraph() || isGenerationPrefillCudaGraph()
        || isEmbeddingStylePrefillCudaGraph() || tokens_per_bs <= 0 || num_tokens_per_bs_ != tokens_per_bs
        || batch_size <= 0 || static_cast<size_t>(batch_size) > max_bs_) {
        return false;
    }
    int64_t graph_key = 0;
    if (!selectDraftPrefillGraphKeyForTokens(batch_size, tokens_per_bs, graph_key)) {
        return false;
    }
    const auto graph_it = graph_instances_.find(graph_key);
    return graph_it != graph_instances_.end() && graph_it->second.is_captured_;
}

#if USING_CUDA
namespace {

bool buildDirectDecodeStep0KernelParams(
    int                                                       batch_size,
    int                                                       position_id_len_factor,
    const CaptureMemoryHold&                                  mem_hold,
    const torch::Tensor&                                      token_ids,
    const torch::Tensor&                                      input_hiddens,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      sequence_lengths_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    bool                                                      require_hiddens,
    mtp_device_kernels::DirectDecodeStep0GraphInputsParams&   kernel_params) {
    const auto& cache = mem_hold.direct_step0_cache_;
    if (!isValidDirectInt32Vec(token_ids, batch_size, cache.device) || token_ids.numel() != batch_size
        || batch_size > cache.cap_input_ids) {
        return false;
    }
    if (!isValidDirectInt32Vec(sequence_lengths_cuda, batch_size, cache.device)
        || sequence_lengths_cuda.numel() != batch_size || batch_size > cache.cap_seq_plus_1) {
        return false;
    }

    const int32_t* src_seq_ptr = sequence_lengths_cuda.data_ptr<int32_t>();
    if (src_seq_ptr == cache.seq_plus_1_ptr
        || cache.seq_targets.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)
        || cache.kv_offset_targets.size()
               > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)) {
        return false;
    }
    for (const auto& target : cache.seq_targets) {
        if (src_seq_ptr == target.ptr || batch_size > target.cg_n) {
            return false;
        }
    }

    if (require_hiddens && !cache.has_hiddens) {
        return false;
    }
    if (!validateDirectHiddensReplayInput(input_hiddens, batch_size, cache)) {
        return false;
    }

    size_t pos_copy_numel = 0;
    if (position_id_len_factor > 0) {
        const auto& captured_pos = mem_hold.py_model_inputs_.combo_position_ids;
        if (!validateComboPositionIdsForReplay(
                position_id_len_factor, batch_size, combo_position_ids, captured_pos, pos_copy_numel)
            || static_cast<size_t>(combo_position_ids.numel()) != pos_copy_numel
            || combo_position_ids.device() != cache.device
            || pos_copy_numel > static_cast<size_t>(cache.cap_pos_ids)) {
            return false;
        }
    }

    if (!validateAndBindDirectBlockTables(batch_size, cache, block_tables_by_tag, kernel_params.block_tables)) {
        return false;
    }
    kernel_params.num_block_tables = static_cast<int32_t>(cache.block_tables.size());
    kernel_params.batch_size       = static_cast<int32_t>(batch_size);
    kernel_params.src_tokens       = token_ids.data_ptr<int32_t>();
    kernel_params.dst_input_ids    = cache.input_ids_ptr;
    kernel_params.cap_input_ids    = cache.cap_input_ids;
    kernel_params.src_seq_lens     = src_seq_ptr;
    kernel_params.dst_seq_plus_1   = cache.seq_plus_1_ptr;
    kernel_params.cap_seq_plus_1   = cache.cap_seq_plus_1;
    if (position_id_len_factor > 0 && cache.pos_ids_ptr != nullptr) {
        kernel_params.src_pos_ids  = combo_position_ids.data_ptr<int32_t>();
        kernel_params.dst_pos_ids  = cache.pos_ids_ptr;
        kernel_params.live_pos_ids = static_cast<int32_t>(pos_copy_numel);
        kernel_params.cap_pos_ids  = cache.cap_pos_ids;
    }
    if (cache.has_hiddens) {
        kernel_params.src_hiddens        = input_hiddens.data_ptr();
        kernel_params.dst_hiddens        = cache.hiddens_ptr;
        kernel_params.live_hiddens_bytes = static_cast<int64_t>(input_hiddens.nbytes());
        kernel_params.cap_hiddens_bytes  = cache.cap_hiddens_bytes;
    }

    kernel_params.num_seq_targets = static_cast<int32_t>(cache.seq_targets.size());
    for (size_t i = 0; i < cache.seq_targets.size(); ++i) {
        kernel_params.seq_targets[i] = mtp_device_kernels::DirectDecodeStep0SeqTargetDesc{
            cache.seq_targets[i].ptr, cache.seq_targets[i].cg_n, cache.seq_targets[i].is_rope_buf ? 1 : 0};
    }
    kernel_params.num_kv_offset_targets = static_cast<int32_t>(cache.kv_offset_targets.size());
    for (size_t j = 0; j < cache.kv_offset_targets.size(); ++j) {
        const auto& kt                     = cache.kv_offset_targets[j];
        kernel_params.kv_offset_targets[j] = mtp_device_kernels::DirectStep0KvOffsetTargetDesc{
            kt.ptr, kt.block_table_idx, kt.rows, kt.cols};
    }
    return true;
}

}  // namespace
#endif

bool CudaGraphRunner::tryRunDirectDecodeStep0(
    int                                                       batch_size,
    const torch::Tensor&                                      token_ids,
    const torch::Tensor&                                      input_hiddens,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      sequence_lengths_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    int64_t&                                                  out_graph_key,
    int&                                                      out_seq_len_headroom,
    PyModelOutputs&                                           out_outputs,
    torch::Tensor&                                            out_logits) {
#if !USING_CUDA
    (void)batch_size;
    (void)token_ids;
    (void)input_hiddens;
    (void)combo_position_ids;
    (void)sequence_lengths_cuda;
    (void)block_tables_by_tag;
    (void)out_graph_key;
    (void)out_seq_len_headroom;
    (void)out_outputs;
    (void)out_logits;
    return false;
#else
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none()
        || prepared_attention_inputs_.load(std::memory_order_acquire)) {
        return false;
    }
    int     real_graph_bs = 0;
    int64_t graph_key     = 0;
    if (!selectDecodeGraphKeyForBatch(batch_size, block_tables_by_tag, real_graph_bs, graph_key)) {
        return false;
    }

    const auto graph_it = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_ || needsHostMirrorsForKey(graph_key)) {
        return false;
    }
    const auto& mem_hold = graph_it->second.mem_hold_;
    const auto& cache    = mem_hold.direct_step0_cache_;
    if (!mem_hold.direct_continuation_ready_ || !cache.ready || cache.captured_bs != real_graph_bs) {
        return false;
    }

    mtp_device_kernels::DirectDecodeStep0GraphInputsParams kernel_params;
    if (!buildDirectDecodeStep0KernelParams(batch_size,
                                            position_id_len_factor_,
                                            mem_hold,
                                            token_ids,
                                            input_hiddens,
                                            combo_position_ids,
                                            sequence_lengths_cuda,
                                            block_tables_by_tag,
                                            /*require_hiddens=*/false,
                                            kernel_params)) {
        return false;
    }

    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.tryRunDirectDecodeStep0");
    last_replay_logits_.reset();
    last_replay_token_ids_.reset();
    last_replay_selected_hidden_.reset();
    out_logits.reset();
    out_outputs = {};

    mtp_device_kernels::invokeMtpPrepareDecodeStep0GraphInputs(kernel_params, cache.device);
    replayGraph(graph_key);
    forward_event_.record(cuda_graph::graphGetCurrentStream());

    out_outputs.hidden_states = mem_hold.decoder_layer_hidden_states_.slice(0, 0, batch_size);
    if (mem_hold.mtp_target_hidden_states_.defined()) {
        out_outputs.mtp_target_hidden_states = mem_hold.mtp_target_hidden_states_.slice(0, 0, batch_size);
    }
    last_replay_logits_ = mem_hold.lm_head_logits_.slice(0, 0, batch_size);
    if (mem_hold.lm_head_token_ids_.defined()) {
        last_replay_token_ids_ = mem_hold.lm_head_token_ids_.slice(0, 0, batch_size);
    }
    out_logits           = last_replay_logits_;
    out_graph_key        = graph_key;
    out_seq_len_headroom = std::numeric_limits<int>::max();
    return true;
#endif
}

void CudaGraphRunner::captureMultiStepDraftGraphs(
    const std::vector<int>& k_steps_list,
    const torch::Tensor&    d2t_map,
    MultiStepSampleFn       sample_fn) {
    captureMultiStepDraftGraphs(
        [k_steps_list](int /*prev_graph_bs*/, int /*real_graph_bs*/) { return k_steps_list; },
        d2t_map,
        std::move(sample_fn));
}

void CudaGraphRunner::captureMultiStepDraftGraphs(
    const std::function<std::vector<int>(int /*prev_graph_bs*/, int /*real_graph_bs*/)>& select_k_steps_fn,
    const torch::Tensor&                                                               d2t_map,
    MultiStepSampleFn                                                                  sample_fn) {
#if !USING_CUDA
    (void)select_k_steps_fn;
    (void)d2t_map;
    (void)sample_fn;
    return;
#else
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none() || !post_forward_logits_fn_
        || capture_range_.empty() || decode_capture_buckets_.empty()) {
        return;
    }
    if (d2t_map.defined() && d2t_map.numel() > 0) {
        RTP_LLM_CHECK_WITH_INFO(d2t_map.is_cuda() && d2t_map.dim() == 1 && d2t_map.scalar_type() == torch::kInt64,
                                "multi-step draft graph d2t_map must be 1D CUDA int64");
    }

    py::gil_scoped_acquire gil;
    c10::InferenceMode     inference_guard(true);
    auto                   collectives = py::module_::import("rtp_llm.models_py.distributed.all_reduce");

    for (int i = static_cast<int>(capture_range_.size()) - 1; i >= 0; --i) {
        const int        bs          = capture_range_[i];
        const int        prev_bs     = (i > 0) ? capture_range_[i - 1] : 0;
        std::vector<int> raw_k_steps = select_k_steps_fn(prev_bs, bs);
        std::sort(raw_k_steps.begin(), raw_k_steps.end());
        raw_k_steps.erase(std::unique(raw_k_steps.begin(), raw_k_steps.end()), raw_k_steps.end());
        if (raw_k_steps.empty()) {
            continue;
        }

        for (int b_idx = static_cast<int>(decode_capture_buckets_.size()) - 1; b_idx >= 0; --b_idx) {
            const auto&   bucket   = decode_capture_buckets_[b_idx];
            const int64_t base_key = decodeGraphKey(bs, bucket.seq_len);
            auto          base_it  = graph_instances_.find(base_key);
            if (base_it == graph_instances_.end() || !base_it->second.is_captured_
                || needsHostMirrorsForKey(base_key)) {
                continue;
            }
            auto&       mem_hold = base_it->second.mem_hold_;
            const auto& cache    = mem_hold.direct_step0_cache_;
            if (!mem_hold.direct_continuation_ready_ || !cache.ready || !cache.has_hiddens
                || cache.captured_bs != bs || !mem_hold.lm_head_logits_.defined()) {
                continue;
            }

            auto& inputs     = mem_hold.py_model_inputs_;
            auto  attn_pyobj = mem_hold.attn_pyobj_;

            auto reset_capture_step0_state = [&]() {
                if (inputs.input_ids.defined() && inputs.input_ids.numel() > 0) {
                    inputs.input_ids.zero_();
                }
                if (inputs.input_hiddens.defined() && inputs.input_hiddens.numel() > 0) {
                    inputs.input_hiddens.zero_();
                }
                if (position_id_len_factor_ > 0 && inputs.combo_position_ids.defined()
                    && inputs.combo_position_ids.numel() > 0) {
                    inputs.combo_position_ids.zero_();
                }
                inputs.attention_inputs.sequence_lengths_plus_1_device.fill_(1);
                for (auto& fmha_buf : mem_hold.direct_fmha_seq_lens_buffers_) {
                    fmha_buf.fill_(1);
                }
                for (auto& rope_buf : mem_hold.direct_rope_seq_lens_buffers_) {
                    rope_buf.zero_();
                }
            };

            auto advance_draft_attention_state = [&]() {
                auto seq_plus_1 = inputs.attention_inputs.sequence_lengths_plus_1_device;
                auto pos_ids    = (position_id_len_factor_ > 0 && inputs.combo_position_ids.defined()) ?
                                      inputs.combo_position_ids :
                                      torch::Tensor();
                mtp_device_kernels::invokeMtpAdvanceDraftInput(seq_plus_1, pos_ids, seq_plus_1, pos_ids);

                const size_t n_fmha = mem_hold.direct_fmha_seq_lens_buffers_.size();
                const size_t n_rope = mem_hold.direct_rope_seq_lens_buffers_.size();
                const size_t n_attn = std::max(n_fmha, n_rope);
                for (size_t idx = 0; idx < n_attn; ++idx) {
                    if (idx < n_fmha && idx < n_rope) {
                        auto f = mem_hold.direct_fmha_seq_lens_buffers_[idx];
                        auto r = mem_hold.direct_rope_seq_lens_buffers_[idx];
                        mtp_device_kernels::invokeMtpAdvanceDraftInput(f, r, f, r);
                    } else if (idx < n_fmha) {
                        auto f = mem_hold.direct_fmha_seq_lens_buffers_[idx];
                        auto e = torch::Tensor();
                        mtp_device_kernels::invokeMtpAdvanceDraftInput(f, e, f, e);
                    } else {
                        auto r = mem_hold.direct_rope_seq_lens_buffers_[idx];
                        auto e = torch::Tensor();
                        mtp_device_kernels::invokeMtpAdvanceDraftInput(r, e, r, e);
                    }
                }
            };

            for (int k_steps : raw_k_steps) {
                if (k_steps < 1 || bucket.seq_len < k_steps + 1) {
                    continue;
                }
                const auto ms_key = std::make_pair(base_key, k_steps);
                if (multi_step_draft_graphs_.find(ms_key) != multi_step_draft_graphs_.end()
                    && multi_step_draft_graphs_[ms_key].is_captured_) {
                    continue;
                }

                auto [it_ms, inserted] = multi_step_draft_graphs_.try_emplace(ms_key);
                (void)inserted;
                auto& inst = it_ms->second;
                inst.real_graph_bs_  = bs;
                inst.seq_len_bucket_ = bucket.seq_len;
                inst.k_steps_        = k_steps;
                inst.out_tokens_ =
                    torch::zeros({k_steps, bs}, torch::TensorOptions().dtype(torch::kInt32).device(cache.device));
                inst.is_captured_ = false;

                auto run_multi_step_body = [&]() {
                    for (int step = 0; step < k_steps; ++step) {
                        auto py_outputs_obj = py_forward_method_(inputs, attn_pyobj);
                        auto step_outputs   = py_outputs_obj.cast<PyModelOutputs>();
                        auto step_hidden    = step_outputs.hidden_states;
                        RTP_LLM_CHECK_WITH_INFO(step_hidden.defined() && step_hidden.is_cuda()
                                                    && step_hidden.sizes() == mem_hold.decoder_layer_hidden_states_.sizes(),
                                                "multi-step draft graph hidden shape mismatch at step %d",
                                                step);
                        auto          step_logits = post_forward_logits_fn_(step_hidden);
                        torch::Tensor step_tokens;
                        if (post_forward_token_ids_fn_) {
                            step_tokens = post_forward_token_ids_fn_(step_logits);
                            if (d2t_map.defined() && d2t_map.numel() > 0) {
                                execMappingDraft2Target({step_tokens, d2t_map, bs, 0, 1});
                            }
                        } else if (sample_fn) {
                            step_tokens = sample_fn(step_logits, bs);
                        } else {
                            step_tokens = at::argmax(step_logits, /*dim=*/-1, /*keepdim=*/false).to(torch::kInt32);
                            if (d2t_map.defined() && d2t_map.numel() > 0) {
                                step_tokens = d2t_map.index_select(0, step_tokens.to(torch::kLong)).to(torch::kInt32);
                            }
                        }
                        auto flat_tok = step_tokens.reshape({bs});
                        if (flat_tok.scalar_type() != torch::kInt32) {
                            flat_tok = flat_tok.to(torch::kInt32);
                        }
                        if (!flat_tok.is_contiguous()) {
                            flat_tok = flat_tok.contiguous();
                        }
                        inst.out_tokens_[step].copy_(flat_tok);

                        if (step + 1 < k_steps) {
                            auto               src_hidden = step_hidden.is_contiguous() ? step_hidden : step_hidden.contiguous();
                            FusedD2DCopyParams d2d;
                            d2d.add(
                                flat_tok.data_ptr(), inputs.input_ids.data_ptr(), static_cast<size_t>(bs) * sizeof(int32_t));
                            d2d.add(src_hidden.data_ptr(),
                                    inputs.input_hiddens.data_ptr(),
                                    static_cast<size_t>(inputs.input_hiddens.numel()) * inputs.input_hiddens.element_size());
                            fusedCopy(d2d);
                            advance_draft_attention_state();
                        }
                    }
                };

                if (!inst.graph_instance_) {
                    inst.graph_instance_ = std::make_unique<GraphInstance>(enable_cuda_graph_debug_mode_);
                }
                {
                    ScopedEnvFlag                    cuda_graph_warmup("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", "1");
                    ScopedCudaGraphWarmupForwardFlag forward_phase;
                    reset_capture_step0_state();
                    run_multi_step_body();
                    reset_capture_step0_state();
                    run_multi_step_body();
                }

                reset_capture_step0_state();
                cuda_graph::graphDeviceSynchronize();
                size_t pre_capture_reserved = cuda_graph::graphReservedBytes();

                {
                    CudaGraphStreamLife stream_life(capture_stream_);
                    auto&               graph = inst.graph_instance_->graph_;
                    if (enable_cuda_graph_debug_mode_) {
                        graph.enable_debug_mode();
                    }
                    collectives.attr("begin_graph_capture")();
                    try {
                        capture_session_may_be_dirty_.store(true, std::memory_order_release);
                        cuda_graph::graphCaptureBegin(graph, shared_graph_pool_);
                        cuda_graph::GraphNcclCaptureContext capture_ctx;
                        CudaGraphCaptureGuard               capture_guard(&capture_ctx);
                        run_multi_step_body();
                        graph.capture_end();
                        collectives.attr("end_graph_capture")();
                    } catch (...) {
                        collectives.attr("abort_graph_capture")();
                        throw;
                    }
                    cuda_graph::finish_capture_session();
                }

                reset_capture_step0_state();
                if (!enable_cuda_graph_debug_mode_) {
                    cuda_graph::graphUpload(inst.graph_instance_->graph_, cuda_graph::graphGetCurrentStream());
                }
                inst.graph_instance_->graph_.replay();
                if (enable_cuda_graph_debug_mode_) {
                    cuda_graph::graphUpload(inst.graph_instance_->graph_, cuda_graph::graphGetCurrentStream());
                }
                cuda_graph::graphDeviceSynchronize();
                reset_capture_step0_state();
                inst.is_captured_                    = true;
                inst.graph_instance_->is_captured_   = true;
                capture_session_may_be_dirty_.store(false, std::memory_order_release);

                size_t post_capture_reserved = cuda_graph::graphReservedBytes();
                size_t graph_pool_delta =
                    post_capture_reserved > pre_capture_reserved ? post_capture_reserved - pre_capture_reserved : 0;
                RTP_LLM_LOG_INFO("[CudaGraph Memory] captured multi-step draft graph bs=%d seq_bucket=%d k_steps=%d: "
                                 "pool_delta=%zu MiB, total_reserved=%zu MiB",
                                 bs,
                                 bucket.seq_len,
                                 k_steps,
                                 graph_pool_delta / 1024 / 1024,
                                 post_capture_reserved / 1024 / 1024);
            }
        }
    }
#endif
}

bool CudaGraphRunner::hasDirectMultiStepDraftReady(int batch_size, int k_steps) const {
#if !USING_CUDA
    (void)batch_size;
    (void)k_steps;
    return false;
#else
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none()
        || prepared_attention_inputs_.load(std::memory_order_acquire) || batch_size <= 0 || k_steps < 1
        || capture_range_.empty() || decode_capture_buckets_.empty()) {
        return false;
    }
    const auto bs_it = std::lower_bound(capture_range_.begin(), capture_range_.end(), batch_size);
    if (bs_it == capture_range_.end()) {
        return false;
    }
    const int real_graph_bs = *bs_it;
    for (const auto& bucket : decode_capture_buckets_) {
        if (bucket.seq_len < k_steps + 1) {
            continue;
        }
        const int64_t base_key = decodeGraphKey(real_graph_bs, bucket.seq_len);
        const auto    ms_it    = multi_step_draft_graphs_.find(std::make_pair(base_key, k_steps));
        if (ms_it != multi_step_draft_graphs_.end() && ms_it->second.is_captured_) {
            return true;
        }
    }
    return false;
#endif
}

bool CudaGraphRunner::tryRunDirectMultiStepDraftDecode(
    int                                                       batch_size,
    int                                                       k_steps,
    const torch::Tensor&                                      token_ids,
    const torch::Tensor&                                      input_hiddens,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      sequence_lengths_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    torch::Tensor&                                            out_tokens) {
#if !USING_CUDA
    (void)batch_size;
    (void)k_steps;
    (void)token_ids;
    (void)input_hiddens;
    (void)combo_position_ids;
    (void)sequence_lengths_cuda;
    (void)block_tables_by_tag;
    (void)out_tokens;
    return false;
#else
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ != 1
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none()
        || prepared_attention_inputs_.load(std::memory_order_acquire) || k_steps < 1) {
        return false;
    }
    int     real_graph_bs = 0;
    int64_t graph_key     = 0;
    if (!selectDecodeGraphKeyForBatch(batch_size, block_tables_by_tag, real_graph_bs, graph_key)) {
        return false;
    }

    const auto graph_it = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_ || needsHostMirrorsForKey(graph_key)) {
        return false;
    }
    auto ms_it = multi_step_draft_graphs_.find(std::make_pair(graph_key, k_steps));
    if (ms_it == multi_step_draft_graphs_.end() || !ms_it->second.is_captured_) {
        return false;
    }
    auto&       inst     = ms_it->second;
    const auto& mem_hold = graph_it->second.mem_hold_;
    const auto& cache    = mem_hold.direct_step0_cache_;
    if (!mem_hold.direct_continuation_ready_ || !cache.ready || cache.captured_bs != real_graph_bs) {
        return false;
    }

    mtp_device_kernels::DirectDecodeStep0GraphInputsParams kernel_params;
    if (!buildDirectDecodeStep0KernelParams(batch_size,
                                            position_id_len_factor_,
                                            mem_hold,
                                            token_ids,
                                            input_hiddens,
                                            combo_position_ids,
                                            sequence_lengths_cuda,
                                            block_tables_by_tag,
                                            /*require_hiddens=*/true,
                                            kernel_params)) {
        return false;
    }

    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.tryRunDirectMultiStepDraftDecode");
    last_replay_logits_.reset();
    last_replay_selected_hidden_.reset();
    out_tokens.reset();

    mtp_device_kernels::invokeMtpPrepareDecodeStep0GraphInputs(kernel_params, cache.device);
    inst.graph_instance_->graph_.replay();
    forward_event_.record(cuda_graph::graphGetCurrentStream());

    out_tokens = inst.out_tokens_.narrow(1, 0, batch_size);
    return true;
#endif
}

#if USING_CUDA
static void populateMultiTokenGraphDescriptor(GraphInstance&                                    inst,
                                              int64_t                                           graph_key,
                                              int                                               batch_size,
                                              int                                               tokens_per_bs,
                                              bool                                              is_draft_prefill,
                                              bool                                              include_raw_graph,
                                              CudaGraphRunner::DirectMultiTokenGraphDescriptor& out_desc) {
    const auto& mem_hold             = inst.mem_hold_;
    const auto& cache                = mem_hold.direct_multi_token_cache_;
    const int64_t live_tokens        = static_cast<int64_t>(batch_size) * tokens_per_bs;
    out_desc.raw_graph               = include_raw_graph ? inst.graph_.raw_cuda_graph() : nullptr;
    out_desc.graph_key               = graph_key;
    out_desc.captured_bs             = cache.captured_bs;
    out_desc.tokens_per_bs           = cache.tokens_per_bs;
    out_desc.input_ids_ptr           = cache.input_ids_ptr;
    out_desc.cap_input_ids           = cache.cap_input_ids;
    out_desc.hiddens_ptr             = cache.hiddens_ptr;
    out_desc.cap_hiddens_bytes       = cache.cap_hiddens_bytes;
    out_desc.hiddens_cols            = cache.hiddens_cols;
    out_desc.hiddens_elem_size       = cache.hiddens_elem_size;
    out_desc.lm_output_indexes_ptr   = cache.lm_output_indexes_ptr;
    out_desc.cap_lm_output_indexes   = cache.cap_lm_output_indexes;
    out_desc.out_hidden_states       = mem_hold.decoder_layer_hidden_states_.slice(0, 0, live_tokens);
    out_desc.out_mtp_target_hiddens  = mem_hold.mtp_target_hidden_states_.defined() ?
                                           mem_hold.mtp_target_hidden_states_.slice(0, 0, live_tokens) :
                                           at::Tensor();
    const int64_t logits_rows        = is_draft_prefill ? batch_size : live_tokens;
    out_desc.out_lm_head_logits      = mem_hold.lm_head_logits_.slice(0, 0, logits_rows);
    out_desc.out_lm_head_token_ids   = mem_hold.lm_head_token_ids_.defined() ?
                                           mem_hold.lm_head_token_ids_.slice(0, 0, logits_rows) :
                                           at::Tensor();
    out_desc.out_selected_hidden     = (is_draft_prefill && mem_hold.lm_head_selected_hidden_.defined()) ?
                                           mem_hold.lm_head_selected_hidden_.slice(0, 0, batch_size) :
                                           at::Tensor();
}

bool CudaGraphRunner::tryPrepareDirectTargetVerifyMerged(
    int                                                       batch_size,
    int                                                       tokens_per_bs,
    const torch::Tensor&                                      token_ids,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      prefix_lengths_cuda,
    const torch::Tensor&                                      sequence_lengths_plus_1_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    mtp_device_kernels::DirectMultiTokenGraphInputsParams&    kernel_params,
    DirectMultiTokenGraphDescriptor&                          out_desc) {
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || !is_target_verify_ || linear_replay_group_count_ > 0
        || tokens_per_bs <= 0 || num_tokens_per_bs_ != tokens_per_bs || engram_window_size_ > 0
        || !py_after_replay_method_.is_none() || prepared_attention_inputs_.load(std::memory_order_acquire)) {
        return false;
    }
    int     real_graph_bs = 0;
    int64_t graph_key     = 0;
    if (!selectDecodeGraphKeyForBatch(batch_size, block_tables_by_tag, real_graph_bs, graph_key)) {
        return false;
    }
    auto graph_it = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_ || needsHostMirrorsForKey(graph_key)) {
        return false;
    }
    const auto& mem_hold = graph_it->second.mem_hold_;
    const auto& cache    = mem_hold.direct_multi_token_cache_;
    if (!cache.ready || cache.is_draft_extend || cache.captured_bs != real_graph_bs
        || cache.tokens_per_bs != tokens_per_bs || cache.has_hiddens) {
        return false;
    }

    const int64_t live_tokens = static_cast<int64_t>(batch_size) * tokens_per_bs;
    if (!isValidDirectInt32Vec(token_ids, live_tokens, cache.device) || token_ids.numel() != live_tokens
        || live_tokens > cache.cap_input_ids) {
        return false;
    }
    if (!isValidDirectInt32Vec(prefix_lengths_cuda, batch_size, cache.device)
        || prefix_lengths_cuda.numel() != batch_size || batch_size > cache.captured_bs) {
        return false;
    }
    const int32_t* src_pfx_ptr = prefix_lengths_cuda.data_ptr<int32_t>();
    if (src_pfx_ptr == cache.prefix_lengths_ptr) {
        return false;
    }
    const int32_t* src_seq_plus_1_ptr = nullptr;
    if (sequence_lengths_plus_1_cuda.defined() && sequence_lengths_plus_1_cuda.numel() > 0) {
        if (!isValidDirectInt32Vec(sequence_lengths_plus_1_cuda, batch_size, cache.device)
            || sequence_lengths_plus_1_cuda.numel() != batch_size) {
            return false;
        }
        src_seq_plus_1_ptr = sequence_lengths_plus_1_cuda.data_ptr<int32_t>();
        if (src_seq_plus_1_ptr == cache.seq_plus_1_ptr) {
            return false;
        }
    }
    if (cache.seq_targets.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)
        || cache.kv_offset_targets.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)) {
        return false;
    }
    for (const auto& target : cache.seq_targets) {
        if (src_pfx_ptr == target.ptr || cache.captured_bs > target.cg_n) {
            return false;
        }
    }

    size_t pos_copy_numel = 0;
    if (position_id_len_factor_ > 0) {
        const auto& captured_pos = mem_hold.py_model_inputs_.combo_position_ids;
        if (!validateComboPositionIdsForReplay(position_id_len_factor_,
                                               static_cast<int>(live_tokens),
                                               combo_position_ids,
                                               captured_pos,
                                               pos_copy_numel)
            || static_cast<size_t>(combo_position_ids.numel()) != pos_copy_numel
            || combo_position_ids.device() != cache.device
            || pos_copy_numel > static_cast<size_t>(cache.cap_pos_ids)) {
            return false;
        }
    }

    kernel_params = mtp_device_kernels::DirectMultiTokenGraphInputsParams{};
    if (!validateAndBindDirectBlockTables(batch_size, cache, block_tables_by_tag, kernel_params.block_tables)) {
        return false;
    }
    kernel_params.batch_size         = static_cast<int32_t>(batch_size);
    kernel_params.tokens_per_bs      = tokens_per_bs;
    kernel_params.cap_bs             = cache.captured_bs;
    kernel_params.is_draft_extend    = 0;
    kernel_params.src_tokens         = token_ids.data_ptr<int32_t>();
    kernel_params.dst_input_ids      = cache.input_ids_ptr;
    kernel_params.cap_input_ids      = cache.cap_input_ids;
    kernel_params.src_prefix_lengths = src_pfx_ptr;
    kernel_params.src_seq_plus_1     = src_seq_plus_1_ptr;
    kernel_params.dst_prefix_lengths = cache.prefix_lengths_ptr;
    kernel_params.dst_input_lengths  = cache.input_lengths_ptr;
    kernel_params.dst_cu_seqlens     = cache.cu_seqlens_ptr;
    kernel_params.dst_cu_kv_seqlens  = cache.cu_kv_seqlens_ptr;
    kernel_params.dst_seq_plus_1     = cache.seq_plus_1_ptr;
    if (position_id_len_factor_ > 0 && cache.pos_ids_ptr != nullptr) {
        kernel_params.src_pos_ids  = combo_position_ids.data_ptr<int32_t>();
        kernel_params.dst_pos_ids  = cache.pos_ids_ptr;
        kernel_params.live_pos_ids = static_cast<int32_t>(pos_copy_numel);
        kernel_params.cap_pos_ids  = cache.cap_pos_ids;
    }
    kernel_params.num_seq_targets = static_cast<int32_t>(cache.seq_targets.size());
    for (size_t i = 0; i < cache.seq_targets.size(); ++i) {
        kernel_params.seq_targets[i] = mtp_device_kernels::DirectDecodeStep0SeqTargetDesc{
            cache.seq_targets[i].ptr, cache.seq_targets[i].cg_n, 0};
    }
    kernel_params.num_block_tables      = static_cast<int32_t>(cache.block_tables.size());
    kernel_params.num_kv_offset_targets = static_cast<int32_t>(cache.kv_offset_targets.size());
    for (size_t j = 0; j < cache.kv_offset_targets.size(); ++j) {
        const auto& kt                     = cache.kv_offset_targets[j];
        kernel_params.kv_offset_targets[j] = mtp_device_kernels::DirectStep0KvOffsetTargetDesc{
            kt.ptr, kt.block_table_idx, kt.rows, kt.cols};
    }

    populateMultiTokenGraphDescriptor(graph_it->second,
                                      graph_key,
                                      batch_size,
                                      tokens_per_bs,
                                      /*is_draft_prefill=*/false,
                                      shouldKeepRawCudaGraph(),
                                      out_desc);
    return true;
}

bool CudaGraphRunner::tryPrepareDirectDraftPrefillMerged(
    int                                                       batch_size,
    int                                                       tokens_per_bs,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      prefix_lengths_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    mtp_device_kernels::DirectMultiTokenGraphInputsParams&    kernel_params,
    DirectMultiTokenGraphDescriptor&                          out_desc) {
    if (!enable_cuda_graph_ || !isMtpDraftPrefillCudaGraph() || isGenerationPrefillCudaGraph()
        || isEmbeddingStylePrefillCudaGraph() || tokens_per_bs <= 0 || num_tokens_per_bs_ != tokens_per_bs
        || engram_window_size_ > 0 || !py_after_replay_method_.is_none() || !post_forward_logits_fn_
        || prepared_attention_inputs_.load(std::memory_order_acquire)) {
        return false;
    }
    int64_t graph_key = 0;
    if (!selectDraftPrefillGraphKeyForTokens(batch_size, tokens_per_bs, graph_key)) {
        return false;
    }
    auto graph_it = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end() || !graph_it->second.is_captured_ || needsHostMirrorsForKey(graph_key)) {
        return false;
    }
    const auto&   mem_hold    = graph_it->second.mem_hold_;
    const auto&   cache       = mem_hold.direct_multi_token_cache_;
    const int64_t live_tokens = static_cast<int64_t>(batch_size) * tokens_per_bs;
    if (!cache.ready || !cache.is_draft_extend || !cache.has_lm_output_indexes || cache.tokens_per_bs != tokens_per_bs
        || batch_size > cache.captured_bs || live_tokens > cache.cap_input_ids
        || batch_size > cache.cap_lm_output_indexes) {
        return false;
    }
    if (!isValidDirectInt32Vec(prefix_lengths_cuda, batch_size, cache.device)
        || prefix_lengths_cuda.numel() != batch_size) {
        return false;
    }
    const int32_t* src_pfx_ptr = prefix_lengths_cuda.data_ptr<int32_t>();
    if (src_pfx_ptr == cache.prefix_lengths_ptr) {
        return false;
    }
    if (cache.seq_targets.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)
        || cache.kv_offset_targets.size() > static_cast<size_t>(mtp_device_kernels::kMaxDirectDecodeStep0SeqTargets)) {
        return false;
    }
    for (const auto& target : cache.seq_targets) {
        if (src_pfx_ptr == target.ptr || cache.captured_bs > target.cg_n) {
            return false;
        }
    }

    size_t pos_copy_numel = 0;
    if (position_id_len_factor_ > 0) {
        const auto& captured_pos = mem_hold.py_model_inputs_.combo_position_ids;
        if (!validateComboPositionIdsForReplay(position_id_len_factor_,
                                               static_cast<int>(live_tokens),
                                               combo_position_ids,
                                               captured_pos,
                                               pos_copy_numel)
            || static_cast<size_t>(combo_position_ids.numel()) != pos_copy_numel
            || combo_position_ids.device() != cache.device
            || pos_copy_numel > static_cast<size_t>(cache.cap_pos_ids)) {
            return false;
        }
    }

    kernel_params = mtp_device_kernels::DirectMultiTokenGraphInputsParams{};
    if (!validateAndBindDirectBlockTables(batch_size, cache, block_tables_by_tag, kernel_params.block_tables)) {
        return false;
    }
    kernel_params.batch_size           = static_cast<int32_t>(batch_size);
    kernel_params.tokens_per_bs        = tokens_per_bs;
    kernel_params.cap_bs               = cache.captured_bs;
    kernel_params.is_draft_extend      = 1;
    kernel_params.defer_dynamic_inputs = 1;
    kernel_params.dst_input_ids        = cache.input_ids_ptr;
    kernel_params.cap_input_ids        = cache.cap_input_ids;
    kernel_params.src_prefix_lengths   = src_pfx_ptr;
    kernel_params.dst_prefix_lengths   = cache.prefix_lengths_ptr;
    kernel_params.dst_input_lengths    = cache.input_lengths_ptr;
    kernel_params.dst_cu_seqlens       = cache.cu_seqlens_ptr;
    kernel_params.dst_cu_kv_seqlens    = cache.cu_kv_seqlens_ptr;
    kernel_params.dst_lm_output_indexes = cache.lm_output_indexes_ptr;
    kernel_params.cap_lm_output_indexes = cache.cap_lm_output_indexes;
    kernel_params.dst_hiddens          = cache.hiddens_ptr;
    kernel_params.cap_hiddens_bytes    = cache.cap_hiddens_bytes;
    if (position_id_len_factor_ > 0 && cache.pos_ids_ptr != nullptr) {
        kernel_params.src_pos_ids  = combo_position_ids.data_ptr<int32_t>();
        kernel_params.dst_pos_ids  = cache.pos_ids_ptr;
        kernel_params.live_pos_ids = static_cast<int32_t>(pos_copy_numel);
        kernel_params.cap_pos_ids  = cache.cap_pos_ids;
    }
    kernel_params.num_seq_targets = static_cast<int32_t>(cache.seq_targets.size());
    for (size_t i = 0; i < cache.seq_targets.size(); ++i) {
        kernel_params.seq_targets[i] = mtp_device_kernels::DirectDecodeStep0SeqTargetDesc{
            cache.seq_targets[i].ptr, cache.seq_targets[i].cg_n, 0};
    }
    kernel_params.num_block_tables      = static_cast<int32_t>(cache.block_tables.size());
    kernel_params.num_kv_offset_targets = static_cast<int32_t>(cache.kv_offset_targets.size());
    for (size_t j = 0; j < cache.kv_offset_targets.size(); ++j) {
        const auto& kt                     = cache.kv_offset_targets[j];
        kernel_params.kv_offset_targets[j] = mtp_device_kernels::DirectStep0KvOffsetTargetDesc{
            kt.ptr, kt.block_table_idx, kt.rows, kt.cols};
    }

    populateMultiTokenGraphDescriptor(graph_it->second,
                                      graph_key,
                                      batch_size,
                                      tokens_per_bs,
                                      /*is_draft_prefill=*/true,
                                      shouldKeepRawCudaGraph(),
                                      out_desc);
    return true;
}
#endif

bool CudaGraphRunner::tryRunDirectTargetVerify(
    int                                                       batch_size,
    int                                                       tokens_per_bs,
    const torch::Tensor&                                      token_ids,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      prefix_lengths_cuda,
    const torch::Tensor&                                      sequence_lengths_plus_1_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    PyModelOutputs&                                           out_outputs,
    torch::Tensor&                                            out_logits) {
#if !USING_CUDA
    (void)batch_size;
    (void)tokens_per_bs;
    (void)token_ids;
    (void)combo_position_ids;
    (void)prefix_lengths_cuda;
    (void)sequence_lengths_plus_1_cuda;
    (void)block_tables_by_tag;
    (void)out_outputs;
    (void)out_logits;
    return false;
#else
    mtp_device_kernels::DirectMultiTokenGraphInputsParams kernel_params;
    DirectMultiTokenGraphDescriptor                       desc;
    if (!tryPrepareDirectTargetVerifyMerged(batch_size,
                                            tokens_per_bs,
                                            token_ids,
                                            combo_position_ids,
                                            prefix_lengths_cuda,
                                            sequence_lengths_plus_1_cuda,
                                            block_tables_by_tag,
                                            kernel_params,
                                            desc)) {
        return false;
    }

    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.tryRunDirectTargetVerify");
    last_replay_logits_.reset();
    last_replay_token_ids_.reset();
    last_replay_selected_hidden_.reset();
    out_logits.reset();
    out_outputs = {};

    const auto& cache = graph_instances_.at(desc.graph_key).mem_hold_.direct_multi_token_cache_;
    mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(kernel_params, cache.device);
    replayGraph(desc.graph_key);
    forward_event_.record(cuda_graph::graphGetCurrentStream());

    out_outputs.hidden_states = desc.out_hidden_states;
    if (desc.out_mtp_target_hiddens.defined()) {
        out_outputs.mtp_target_hidden_states = desc.out_mtp_target_hiddens;
    }
    last_replay_logits_    = desc.out_lm_head_logits;
    last_replay_token_ids_ = desc.out_lm_head_token_ids;
    out_logits             = last_replay_logits_;
    return true;
#endif
}

bool CudaGraphRunner::tryRunDirectDraftPrefill(
    int                                                       batch_size,
    int                                                       tokens_per_bs,
    const torch::Tensor&                                      token_ids,
    const torch::Tensor&                                      input_hiddens,
    const torch::Tensor&                                      combo_position_ids,
    const torch::Tensor&                                      prefix_lengths_cuda,
    const torch::Tensor&                                      lm_output_indexes_cuda,
    const std::vector<std::pair<std::string, torch::Tensor>>& block_tables_by_tag,
    PyModelOutputs&                                           out_outputs,
    torch::Tensor&                                            out_logits,
    torch::Tensor&                                            out_selected_hidden) {
#if !USING_CUDA
    (void)batch_size;
    (void)tokens_per_bs;
    (void)token_ids;
    (void)input_hiddens;
    (void)combo_position_ids;
    (void)prefix_lengths_cuda;
    (void)lm_output_indexes_cuda;
    (void)block_tables_by_tag;
    (void)out_outputs;
    (void)out_logits;
    (void)out_selected_hidden;
    return false;
#else
    mtp_device_kernels::DirectMultiTokenGraphInputsParams kernel_params;
    DirectMultiTokenGraphDescriptor                       desc;
    if (!tryPrepareDirectDraftPrefillMerged(batch_size,
                                            tokens_per_bs,
                                            combo_position_ids,
                                            prefix_lengths_cuda,
                                            block_tables_by_tag,
                                            kernel_params,
                                            desc)) {
        return false;
    }
    const auto&   mem_hold    = graph_instances_.at(desc.graph_key).mem_hold_;
    const auto&   cache       = mem_hold.direct_multi_token_cache_;
    const int64_t live_tokens = static_cast<int64_t>(batch_size) * tokens_per_bs;
    if (!isValidDirectInt32Vec(token_ids, live_tokens, cache.device) || token_ids.numel() != live_tokens) {
        return false;
    }
    if (!isValidDirectInt32Vec(lm_output_indexes_cuda, batch_size, cache.device)
        || lm_output_indexes_cuda.numel() != batch_size) {
        return false;
    }
    const int32_t* src_lm_idx_ptr = lm_output_indexes_cuda.data_ptr<int32_t>();
    if (src_lm_idx_ptr == cache.lm_output_indexes_ptr) {
        return false;
    }
    if (!validateDirectHiddensReplayInput(input_hiddens, live_tokens, cache)) {
        return false;
    }
    kernel_params.defer_dynamic_inputs  = 0;
    kernel_params.src_tokens            = token_ids.data_ptr<int32_t>();
    kernel_params.src_lm_output_indexes = src_lm_idx_ptr;
    if (cache.has_hiddens) {
        kernel_params.src_hiddens        = input_hiddens.data_ptr();
        kernel_params.live_hiddens_bytes = static_cast<int64_t>(input_hiddens.nbytes());
    }

    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.tryRunDirectDraftPrefill");
    last_replay_logits_.reset();
    last_replay_token_ids_.reset();
    last_replay_selected_hidden_.reset();
    out_logits.reset();
    out_selected_hidden.reset();
    out_outputs = {};

    mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(kernel_params, cache.device);
    replayGraph(desc.graph_key);
    forward_event_.record(cuda_graph::graphGetCurrentStream());

    out_outputs.hidden_states = desc.out_hidden_states;
    if (desc.out_mtp_target_hiddens.defined()) {
        out_outputs.mtp_target_hidden_states = desc.out_mtp_target_hiddens;
    }
    last_replay_logits_    = desc.out_lm_head_logits;
    last_replay_token_ids_ = desc.out_lm_head_token_ids;
    out_logits             = last_replay_logits_;
    if (desc.out_selected_hidden.defined()) {
        last_replay_selected_hidden_ = desc.out_selected_hidden;
        out_selected_hidden          = last_replay_selected_hidden_;
    }
    return true;
#endif
}

bool CudaGraphRunner::tryGetRealGraphPrefillSeqLen(const PyModelInputs& inputs,
                                                   CudaGraphState&      state,
                                                   bool                 observe_fallback) {
    if (!inputs.attention_inputs.input_lengths.defined() || inputs.attention_inputs.input_lengths.dim() != 1) {
        state.generation_prefill_status = GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID;
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("prefill cuda graph: input_lengths must be rank 1, fallback to normal run");
        }
        return false;
    }
    if (inputs.input_ids.defined() && inputs.input_ids.numel() > 0
        && (inputs.input_ids.dim() != 1 || inputs.input_ids.numel() > std::numeric_limits<int>::max())) {
        state.generation_prefill_status = GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID;
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("prefill cuda graph: input_ids must be a rank-1 int-sized tensor, fallback to normal "
                                "run");
        }
        return false;
    }
    state.current_seq_len = inferTotalTokensNoSync(inputs);
    if (state.current_seq_len <= 0) {
        state.generation_prefill_status = GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID;
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("prefill cuda graph: total token count is unavailable, fallback to normal run");
        }
        return false;
    }
    if (capture_range_.empty()) {
        state.generation_prefill_status = GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE;
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("prefill cuda graph: capture_range_ is empty, cannot run");
        }
        return false;
    }
    // Request-lane draft graphs retain num_tokens_per_bs_ lanes per request
    // even when acceptance leaves fewer packed tokens.
    int required_capacity = state.current_seq_len;
    const auto request_rows = inputs.attention_inputs.input_lengths.numel();
    if (usesFixedCapacityMtpDraftPrefillCudaGraph()) {
        if (request_rows <= 0 || request_rows > static_cast<int64_t>(max_bs_)) {
            return false;
        }
        required_capacity = std::max(required_capacity, static_cast<int>(request_rows) * num_tokens_per_bs_);
    } else if (!isGenerationPrefillCudaGraph() && request_rows > static_cast<int64_t>(max_bs_)) {
        // Ordinary draft/embedding prefill graphs capture exactly max_bs_
        // request rows. max_generate_batch_size can admit decode batches past
        // concurrency_limit, and their packed tokens can still fit a captured
        // bucket, so reject wider batches here and run them eager instead of
        // failing the block-table row check during graph preparation.
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("prefill cuda graph: %ld requests exceed captured rows %zu, fallback to normal run",
                                static_cast<long>(request_rows),
                                max_bs_);
        }
        return false;
    }
    auto it = std::lower_bound(capture_range_.begin(), capture_range_.end(), required_capacity);
    // No captured graph for seq_len >= current (all captures smaller than requested)
    if (it == capture_range_.end()) {
        if (isGenerationPrefillCudaGraph()) {
            state.generation_prefill_status = GenerationPrefillCudaGraphStatus::INPUT_TOKENS_EXCEED_CAPTURE_LIMIT;
            if (observe_fallback) {
                const FallbackTick tick =
                    tickFallback(generation_prefill_cuda_graph_fallback_log_counts_[static_cast<size_t>(
                        GenerationPrefillCudaGraphStatus::INPUT_TOKENS_EXCEED_CAPTURE_LIMIT)]);
                if (tick.should_log) {
                    RTP_LLM_LOG_WARNING("generation prefill CUDA graph fallback "
                                        "reason=input_tokens_exceed_capture_limit "
                                        "tokens=%d max_bucket=%d "
                                        "fallback_count=%llu",
                                        state.current_seq_len,
                                        capture_range_.back(),
                                        static_cast<unsigned long long>(tick.count));
                }
            }
        } else if (observe_fallback) {
            RTP_LLM_LOG_WARNING("prefill seq_len %d exceeds max captured %d, fallback to normal run",
                                state.current_seq_len,
                                capture_range_.back());
        }
        return false;
    }
    state.current_real_graph_seq_len = *it;
    state.current_batch_size         = inputs.attention_inputs.input_lengths.size(0);
    if (isGenerationPrefillCudaGraph()) {
        state.real_request_count          = state.current_batch_size;
        state.real_token_count            = state.current_seq_len;
        state.graph_token_capacity        = state.current_real_graph_seq_len;
        state.graph_request_capacity      = generation_prefill_cuda_graph_max_requests_;
        state.captured_backend_batch_size = static_cast<int>(max_bs_);
    }
    return true;
}

void CudaGraphRunner::initDecodeCaptureBuckets() {
    if (!decode_capture_buckets_.empty()) {
        RTP_LLM_CHECK_WITH_INFO(
            decode_capture_buckets_.back().seq_len == max_seq_len_
                && decode_capture_buckets_.back().kernel_block_table_width == max_kernel_block_table_width_,
            "Precomputed decode capture buckets must end at (max_seq_len=%d, max_width=%lld), got (%d, %lld)",
            max_seq_len_,
            static_cast<long long>(max_kernel_block_table_width_),
            decode_capture_buckets_.back().seq_len,
            static_cast<long long>(decode_capture_buckets_.back().kernel_block_table_width));
        for (size_t i = 0; i < decode_capture_buckets_.size(); ++i) {
            const auto& b = decode_capture_buckets_[i];
            RTP_LLM_CHECK_WITH_INFO(b.seq_len > 0 && b.seq_len <= max_seq_len_,
                                    "Invalid decode capture bucket seq_len=%d (max_seq_len=%d)",
                                    b.seq_len,
                                    max_seq_len_);
            RTP_LLM_CHECK_WITH_INFO(
                b.kernel_block_table_width > 0 && b.kernel_block_table_width <= max_kernel_block_table_width_,
                "Invalid decode capture bucket width=%lld (max=%lld)",
                static_cast<long long>(b.kernel_block_table_width),
                static_cast<long long>(max_kernel_block_table_width_));
            RTP_LLM_CHECK_WITH_INFO(b.selection_block_width >= 0
                                        && b.selection_block_width <= b.kernel_block_table_width,
                                    "Invalid decode capture bucket selection width=%lld (bucket_width=%lld)",
                                    static_cast<long long>(b.selection_block_width),
                                    static_cast<long long>(b.kernel_block_table_width));
            if (i > 0) {
                RTP_LLM_CHECK_WITH_INFO(decode_capture_buckets_[i - 1].seq_len < b.seq_len
                                            && decode_capture_buckets_[i - 1].kernel_block_table_width
                                                   <= b.kernel_block_table_width,
                                        "Decode capture buckets must be strictly increasing in seq_len");
            }
        }
        return;
    }

    std::vector<int> target_seq_lens;
    target_seq_lens.reserve(decode_capture_seq_len_buckets_.size() + 1);
    for (int seq_len : decode_capture_seq_len_buckets_) {
        RTP_LLM_CHECK_WITH_INFO(
            seq_len > 0, "DECODE_CAPTURE_SEQ_LEN_BUCKETS bucket must be positive, got %d", seq_len);
        if (seq_len < max_seq_len_) {
            target_seq_lens.push_back(seq_len);
        }
    }
    target_seq_lens.push_back(max_seq_len_);
    std::sort(target_seq_lens.begin(), target_seq_lens.end());
    target_seq_lens.erase(std::unique(target_seq_lens.begin(), target_seq_lens.end()), target_seq_lens.end());

    decode_capture_buckets_.reserve(target_seq_lens.size());
    for (int bucket_seq_len : target_seq_lens) {
        if (bucket_seq_len >= max_seq_len_) {
            decode_capture_buckets_.push_back(
                DecodeCaptureLengthBucket{max_seq_len_, max_kernel_block_table_width_, max_kernel_block_table_width_});
        } else {
            const int64_t num                = static_cast<int64_t>(bucket_seq_len) * max_kernel_block_table_width_;
            const int64_t proportional_floor = std::min(max_kernel_block_table_width_, num / max_seq_len_);
            const int64_t proportional_ceil  = std::min(
                max_kernel_block_table_width_, std::max<int64_t>(1, (num + max_seq_len_ - 1) / max_seq_len_));
            decode_capture_buckets_.push_back(
                DecodeCaptureLengthBucket{bucket_seq_len, proportional_ceil, proportional_floor});
        }
    }
}

int CudaGraphRunner::trySelectDecodeSeqLenBucket(const PyModelInputs& inputs, bool observe_fallback) const {
    if (decode_capture_buckets_.empty()) {
        return -1;
    }
    if (decode_capture_buckets_.size() == 1) {
        return 0;
    }

    const int          bs = static_cast<int>(inputs.attention_inputs.input_lengths.size(0));
    std::optional<int> host_max_total_len;
    if (!is_target_verify_) {
        const auto& seq_lens = inputs.attention_inputs.sequence_lengths;
        if (seq_lens.defined() && !seq_lens.is_cuda() && seq_lens.scalar_type() == torch::kInt32
            && seq_lens.is_contiguous() && seq_lens.dim() == 1 && seq_lens.numel() >= bs) {
            const int32_t* ptr     = seq_lens.data_ptr<int32_t>();
            int            max_val = 0;
            for (int i = 0; i < bs; ++i) {
                max_val = std::max(max_val, ptr[i] + 1);
            }
            host_max_total_len = max_val;
        }
    } else {
        const auto& prefix_lens = inputs.attention_inputs.prefix_lengths;
        const auto& input_lens  = inputs.attention_inputs.input_lengths;
        if (prefix_lens.defined() && !prefix_lens.is_cuda() && prefix_lens.scalar_type() == torch::kInt32
            && prefix_lens.is_contiguous() && prefix_lens.dim() == 1 && prefix_lens.numel() >= bs
            && input_lens.defined() && !input_lens.is_cuda() && input_lens.scalar_type() == torch::kInt32
            && input_lens.is_contiguous() && input_lens.dim() == 1 && input_lens.numel() >= bs) {
            const int32_t* p_ptr   = prefix_lens.data_ptr<int32_t>();
            const int32_t* i_ptr   = input_lens.data_ptr<int32_t>();
            int            max_val = 0;
            for (int i = 0; i < bs; ++i) {
                max_val = std::max(max_val, p_ptr[i] + i_ptr[i]);
            }
            host_max_total_len = max_val;
        }
    }

    if (host_max_total_len.has_value()) {
        for (size_t i = 0; i < decode_capture_buckets_.size(); ++i) {
            if (*host_max_total_len <= decode_capture_buckets_[i].seq_len) {
                return static_cast<int>(i);
            }
        }
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("decode total seq_len %d exceeds max captured bucket %d, fallback to normal run",
                                *host_max_total_len,
                                decode_capture_buckets_.back().seq_len);
        }
        return -1;
    }

    int64_t live_block_width = -1;
    auto    update_width     = [&live_block_width](const PyAttentionInputs& attn) {
        if (attn.kv_cache_kernel_block_id_device.defined() && attn.kv_cache_kernel_block_id_device.dim() == 2) {
            live_block_width = std::max(live_block_width, attn.kv_cache_kernel_block_id_device.size(1));
        } else if (attn.kv_cache_kernel_block_id.defined() && attn.kv_cache_kernel_block_id.dim() == 2) {
            live_block_width = std::max(live_block_width, attn.kv_cache_kernel_block_id.size(1));
        }
    };
    if (inputs.attention_inputs_by_tag.empty()) {
        update_width(inputs.attention_inputs);
    } else {
        for (const auto& [tag, attn] : inputs.attention_inputs_by_tag) {
            (void)tag;
            update_width(attn);
        }
    }
    if (live_block_width <= 0) {
        return static_cast<int>(decode_capture_buckets_.size() - 1);
    }
    for (size_t i = 0; i + 1 < decode_capture_buckets_.size(); ++i) {
        if (live_block_width <= decode_capture_buckets_[i].selection_block_width) {
            return static_cast<int>(i);
        }
    }
    return static_cast<int>(decode_capture_buckets_.size() - 1);
}

bool CudaGraphRunner::tryGetRealGraphDecodeBatchSize(const PyModelInputs& inputs,
                                                     CudaGraphState&      state,
                                                     bool                 observe_fallback) {
    if (!inputs.attention_inputs.input_lengths.defined() || inputs.attention_inputs.input_lengths.dim() != 1) {
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("decode cuda graph: input_lengths must be rank 1, fallback to normal run");
        }
        return false;
    }
    int cuda_graph_bs        = inputs.attention_inputs.input_lengths.size(0);
    state.current_batch_size = cuda_graph_bs;
    RTP_LLM_LOG_DEBUG("canRun judge for batch size: %d", cuda_graph_bs);
    if (capture_range_.empty()) {
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("decode cuda graph: capture_range_ is empty, cannot run");
        }
        return false;
    }
    auto it = std::lower_bound(capture_range_.begin(), capture_range_.end(), state.current_batch_size);
    // No captured graph for batch >= current (all captures smaller)
    if (it == capture_range_.end()) {
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("decode batch size %d exceeds max captured %d, fallback to normal run",
                                state.current_batch_size,
                                capture_range_.back());
        }
        return false;
    }
    const int bucket_idx = trySelectDecodeSeqLenBucket(inputs, observe_fallback);
    if (bucket_idx < 0) {
        return false;
    }
    state.current_real_graph_bs      = *it;
    state.current_real_graph_seq_len = decode_capture_buckets_[bucket_idx].seq_len;
    RTP_LLM_LOG_DEBUG("batch size used in replay: %d (graph key %d, seq_len_bucket %d)",
                      state.current_batch_size,
                      state.current_real_graph_bs,
                      state.current_real_graph_seq_len);

    if (inputs.attention_inputs.is_prefill) {
        if (inputs.input_ids.defined() && inputs.input_ids.numel() > 0
            && (inputs.input_ids.dim() != 1 || inputs.input_ids.numel() > std::numeric_limits<int>::max())) {
            if (observe_fallback) {
                RTP_LLM_LOG_WARNING(
                    "decode cuda graph: prefill input_ids must be a rank-1 int-sized tensor, fallback to normal run");
            }
            return false;
        }
        state.seq_len_sum = inferTotalTokensNoSync(inputs);
        if (state.seq_len_sum <= 0) {
            if (observe_fallback) {
                RTP_LLM_LOG_WARNING("decode cuda graph: prefill token count is unavailable, fallback to normal run");
            }
            return false;
        }
    } else {
        state.seq_len_sum = cuda_graph_bs;
    }
    RTP_LLM_LOG_DEBUG("can run cuda graph for decode");
    return true;
}

bool CudaGraphRunner::validateComboPositionIds(const PyModelInputs&  inputs,
                                               const CudaGraphState& state,
                                               const torch::Tensor&  captured_position_ids,
                                               size_t&               copy_numel) const {
    const int token_count = is_prefill_cuda_graph_mode_ ? state.current_seq_len : state.seq_len_sum;
    return validateComboPositionIdsForReplay(
        position_id_len_factor_, token_count, inputs.combo_position_ids, captured_position_ids, copy_numel);
}

bool CudaGraphRunner::canReplaySelectedGraph(const PyModelInputs&  inputs,
                                             const CudaGraphState& state,
                                             CudaGraphCheckMode    mode) const {
    const bool    observe_fallback = mode == CudaGraphCheckMode::FORWARD;
    const int64_t graph_key        = getGraphKey(state);
    const auto    graph_it         = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end()) {
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING(
                "CUDA graph key %lld was not captured, fallback to normal run", static_cast<long long>(graph_key));
        }
        return false;
    }

    if (isGenerationPrefillCudaGraph()) {
        const auto& captured_bert_inputs = graph_it->second.mem_hold_.py_model_inputs_.bert_embedding_inputs;
        const auto  dynamic_ids_match    = [mode, &state](const torch::Tensor& src, const torch::Tensor& dst) {
            if (!dst.defined() || dst.numel() == 0) {
                return true;
            }
            if ((!src.defined() || src.numel() == 0) && mode == CudaGraphCheckMode::PREPARE) {
                // Preparation contains attention metadata only. The forward
                // path supplies BERT IDs; prepareInputData() validates and
                // refreshes them immediately before generation-prefill replay.
                return true;
            }
            return src.defined() && src.is_cuda() && src.scalar_type() == torch::kInt32 && src.is_contiguous()
                   && src.dim() == 1 && src.numel() == state.current_seq_len && dst.is_cuda()
                   && dst.scalar_type() == torch::kInt32 && dst.is_contiguous() && dst.dim() == 1
                   && dst.numel() >= state.current_real_graph_seq_len;
        };
        if (!dynamic_ids_match(inputs.bert_embedding_inputs.combo_position_ids, captured_bert_inputs.combo_position_ids)
            || !dynamic_ids_match(inputs.bert_embedding_inputs.combo_tokens_type_ids,
                                  captured_bert_inputs.combo_tokens_type_ids)) {
            if (observe_fallback) {
                RTP_LLM_LOG_WARNING(
                    "BERT embedding metadata is incompatible with prefill CUDA graph key %lld, fallback to normal run",
                    static_cast<long long>(graph_key));
            }
            return false;
        }
    }

    size_t      copy_numel            = 0;
    const auto& captured_position_ids = graph_it->second.mem_hold_.py_model_inputs_.combo_position_ids;
    if (!validateComboPositionIds(inputs, state, captured_position_ids, copy_numel)) {
        if (observe_fallback) {
            const FallbackTick tick = tickFallback(combo_position_fallback_count_);
            // Log the first fallback and then at powers of two. This keeps the
            // decode hot path quiet while retaining a monotonic, observable count.
            if (tick.should_log) {
                RTP_LLM_LOG_WARNING(
                    "combo_position_ids are incompatible with CUDA graph key %lld: factor=%d, src_numel=%lld, "
                    "dst_numel=%lld; fallback to normal run (fallback_count=%llu)",
                    static_cast<long long>(graph_key),
                    position_id_len_factor_,
                    inputs.combo_position_ids.defined() ? static_cast<long long>(inputs.combo_position_ids.numel()) :
                                                          -1LL,
                    captured_position_ids.defined() ? static_cast<long long>(captured_position_ids.numel()) : -1LL,
                    static_cast<unsigned long long>(tick.count));
            }
        }
        return false;
    }
    const auto& captured_inputs = graph_it->second.mem_hold_.py_model_inputs_;
    if (inputs.attention_inputs.linear_replay.has_value()
        != captured_inputs.attention_inputs.linear_replay.has_value()) {
        return false;
    }
    if (isGenerationPrefillCudaGraph()) {
        const auto table_fits = [](const PyAttentionInputs& source, const PyAttentionInputs& destination) {
            return source.kv_cache_kernel_block_id.defined() && destination.kv_cache_kernel_block_id.defined()
                   && source.kv_cache_kernel_block_id.dim() == 2 && destination.kv_cache_kernel_block_id.dim() == 2
                   && source.kv_cache_kernel_block_id.size(1) <= destination.kv_cache_kernel_block_id.size(1);
        };
        if (inputs.attention_inputs_by_tag.empty()) {
            if (!table_fits(inputs.attention_inputs, captured_inputs.attention_inputs)) {
                return false;
            }
        } else {
            for (const auto& tag : kv_cache_group_tags_) {
                if (!table_fits(inputs.attention_inputs_by_tag.at(tag),
                                captured_inputs.attention_inputs_by_tag.at(tag))) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool CudaGraphRunner::canRun(const PyModelInputs& inputs, CudaGraphState& state, CudaGraphCheckMode mode) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.canRun");
    const bool observe_fallback = mode == CudaGraphCheckMode::FORWARD;
    if (!enable_cuda_graph_) {
        return false;
    }
    if (isGenerationPrefillCudaGraph()) {
        state.generation_prefill_status = GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
        auto fallback                   = [&](const char* reason, GenerationPrefillCudaGraphStatus status) {
            state.generation_prefill_status = status;
            if (observe_fallback) {
                const FallbackTick tick =
                    tickFallback(generation_prefill_cuda_graph_fallback_log_counts_[static_cast<size_t>(status)]);
                if (tick.should_log) {
                    RTP_LLM_LOG_WARNING("generation prefill CUDA graph fallback reason=%s fallback_count=%llu",
                                        reason,
                                        static_cast<unsigned long long>(tick.count));
                }
            }
            return false;
        };
        if (!inputs.attention_inputs.is_prefill || inputs.attention_inputs.is_target_verify) {
            return fallback("mixed_prefill_decode_batch",
                            GenerationPrefillCudaGraphStatus::MIXED_PREFILL_DECODE_NOT_SUPPORTED);
        }
        if (!inputs.attention_inputs.input_lengths.defined() || inputs.attention_inputs.input_lengths.is_cuda()
            || inputs.attention_inputs.input_lengths.dim() != 1) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        const int64_t real_requests_i64 = inputs.attention_inputs.input_lengths.size(0);
        if (real_requests_i64 <= 0 || real_requests_i64 > generation_prefill_cuda_graph_max_requests_) {
            return fallback("request_capacity_exceeded",
                            GenerationPrefillCudaGraphStatus::REQUEST_COUNT_EXCEED_CAPTURE_LIMIT);
        }
        const int  real_requests   = static_cast<int>(real_requests_i64);
        const auto host_i32_vector = [](const torch::Tensor& tensor, int64_t expected_numel) {
            return tensor.defined() && !tensor.is_cuda() && tensor.scalar_type() == torch::kInt32
                   && tensor.is_contiguous() && tensor.dim() == 1 && tensor.numel() == expected_numel;
        };
        if (!host_i32_vector(inputs.attention_inputs.input_lengths, real_requests)
            || !host_i32_vector(inputs.attention_inputs.cu_seqlens, real_requests + 1)) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        if (!inputs.attention_inputs.prefix_lengths.defined() || inputs.attention_inputs.prefix_lengths.is_cuda()
            || inputs.attention_inputs.prefix_lengths.numel() != real_requests) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        if (!host_i32_vector(inputs.attention_inputs.prefix_lengths, real_requests)) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        const int   inferred_tokens = inferTotalTokensNoSync(inputs);
        int64_t     length_sum      = 0;
        const auto* input_lengths   = inputs.attention_inputs.input_lengths.data_ptr<int32_t>();
        for (int i = 0; i < real_requests; ++i) {
            if (input_lengths[i] <= 0) {
                return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
            }
            if (input_lengths[i] > request_max_seq_len_) {
                return fallback("input_tokens_exceed_capture_limit",
                                GenerationPrefillCudaGraphStatus::INPUT_TOKENS_EXCEED_CAPTURE_LIMIT);
            }
            length_sum += input_lengths[i];
        }
        if (length_sum > max_seq_len_) {
            return fallback("input_tokens_exceed_capture_limit",
                            GenerationPrefillCudaGraphStatus::INPUT_TOKENS_EXCEED_CAPTURE_LIMIT);
        }
        if (inferred_tokens <= 0 || length_sum != static_cast<int64_t>(inferred_tokens)) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        if (mode == CudaGraphCheckMode::FORWARD && !inputs.input_ids.defined()) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        if (inputs.input_ids.defined()
            && (!inputs.input_ids.is_cuda() || inputs.input_ids.scalar_type() != torch::kInt32
                || inputs.input_ids.dim() != 1 || !inputs.input_ids.is_contiguous()
                || inputs.input_ids.numel() != inferred_tokens)) {
            return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
        }
        const auto* prefix_lengths = inputs.attention_inputs.prefix_lengths.data_ptr<int32_t>();
        for (int i = 0; i < real_requests; ++i) {
            if (prefix_lengths[i] != 0) {
                return fallback("prefix_nonzero", GenerationPrefillCudaGraphStatus::PREFIX_CACHE_NOT_SUPPORTED);
            }
        }
        if (inputs.attention_inputs.cache_store_inputs.has_value()) {
            return fallback("pd_cache_store_input", GenerationPrefillCudaGraphStatus::PD_CACHE_STORE_NOT_SUPPORTED);
        }
        const auto tensor_has_elements = [](const torch::Tensor& tensor) {
            return tensor.defined() && tensor.numel() > 0;
        };
        // Multimodal-capable models such as Qwen3-VL are graph-safe for a
        // text-only request: all of these request-side fields are empty in
        // that case. Actual multimodal payloads are dynamic and are not part
        // of the first-version capture contract, so fail closed per request
        // instead of disabling the model at startup.
        const bool has_multimodal_payload = !inputs.multimodal_inputs.multimodal_features.empty()
                                            || !inputs.multimodal_inputs.mm_extra_input.empty()
                                            || tensor_has_elements(inputs.multimodal_inputs.mm_features_locs)
                                            || tensor_has_elements(inputs.embedding_inputs.text_tokens_mask);
        if (has_multimodal_payload) {
            return fallback("multimodal_input", GenerationPrefillCudaGraphStatus::MULTIMODAL_INPUT_NOT_SUPPORTED);
        }
        if (tensor_has_elements(inputs.embedding_inputs.combo_tokens_type_ids)) {
            return fallback("token_type_input", GenerationPrefillCudaGraphStatus::TOKEN_TYPE_INPUT_NOT_SUPPORTED);
        }
        const auto block_table_ready = [real_requests](const PyAttentionInputs& attn_inputs) {
            return attn_inputs.kv_cache_kernel_block_id.defined()
                   && attn_inputs.kv_cache_kernel_block_id_device.defined()
                   && attn_inputs.kv_cache_kernel_block_id.dim() == 2
                   && attn_inputs.kv_cache_kernel_block_id_device.dim() == 2
                   && !attn_inputs.kv_cache_kernel_block_id.is_cuda()
                   && attn_inputs.kv_cache_kernel_block_id.scalar_type() == torch::kInt32
                   && attn_inputs.kv_cache_kernel_block_id.is_contiguous()
                   && attn_inputs.kv_cache_kernel_block_id.size(0) == real_requests
                   && attn_inputs.kv_cache_kernel_block_id_device.is_cuda()
                   && attn_inputs.kv_cache_kernel_block_id_device.scalar_type() == torch::kInt32
                   && attn_inputs.kv_cache_kernel_block_id_device.is_contiguous()
                   && attn_inputs.kv_cache_kernel_block_id_device.size(0) == real_requests
                   && attn_inputs.kv_cache_kernel_block_id_device.size(1)
                          == attn_inputs.kv_cache_kernel_block_id.size(1);
        };
        if (inputs.attention_inputs_by_tag.empty()) {
            if (!block_table_ready(inputs.attention_inputs)) {
                return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
            }
        } else {
            for (const auto& [tag, attn_inputs] : inputs.attention_inputs_by_tag) {
                (void)tag;
                if (!block_table_ready(attn_inputs)) {
                    return fallback("metadata_mismatch", GenerationPrefillCudaGraphStatus::INPUT_METADATA_INVALID);
                }
            }
        }
    }

    if (kv_cache_group_tags_.size() > 1) {
        if (inputs.attention_inputs_by_tag.size() != kv_cache_group_tags_.size()) {
            if (observe_fallback) {
                RTP_LLM_LOG_WARNING("Tagged kv cache size mismatch: inputs=%zu, captured=%zu, fallback to normal run.",
                                    inputs.attention_inputs_by_tag.size(),
                                    kv_cache_group_tags_.size());
            }
            return false;
        }
        for (const auto& tag : kv_cache_group_tags_) {
            if (inputs.attention_inputs_by_tag.find(tag) == inputs.attention_inputs_by_tag.end()) {
                if (observe_fallback) {
                    RTP_LLM_LOG_WARNING("Tagged kv cache is missing tag=%s, fallback to normal run.", tag.c_str());
                }
                return false;
            }
        }
    } else if (!inputs.attention_inputs_by_tag.empty()) {
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING(
                "Tagged kv cache input does not match a single-group CUDA graph, fallback to normal run.");
        }
        return false;
    }

    if (is_target_verify_) {
        if (!inputs.attention_inputs.is_target_verify || !inputs.attention_inputs.is_prefill) {
            return false;
        }
        if (!tryGetRealGraphDecodeBatchSize(inputs, state, observe_fallback)) {
            return false;
        }
        const int expected_tokens = state.current_batch_size * num_tokens_per_bs_;
        if (state.seq_len_sum != expected_tokens) {
            if (observe_fallback) {
                RTP_LLM_LOG_WARNING(
                    "target-verify decode graph expects %d tokens (%d batches * %d), got %d, fallback to normal run.",
                    expected_tokens,
                    state.current_batch_size,
                    num_tokens_per_bs_,
                    state.seq_len_sum);
            }
            return false;
        }
        if (inputs.input_hiddens.defined() && inputs.input_hiddens.numel() > 0
            && inputs.input_hiddens.size(0) != expected_tokens) {
            if (observe_fallback) {
                RTP_LLM_LOG_WARNING(
                    "target-verify decode graph expects %d input-hidden rows, got %ld, fallback to normal run.",
                    expected_tokens,
                    static_cast<long>(inputs.input_hiddens.size(0)));
            }
            return false;
        }
        return canReplaySelectedGraph(inputs, state, mode);
    }

    if (inputs.attention_inputs.is_prefill && !is_prefill_cuda_graph_mode_) {
        return false;
    }

    if (is_prefill_cuda_graph_mode_) {
        // Multimodal fail-closed, mirroring the generation-prefill branch
        // above: the prefill graph is captured with empty embedding_inputs,
        // so the recorded embedding kernel is the UNMASKED variant. A
        // mask-carrying (MM) input replayed here would gather feature-hash
        // "ids" (>= vocab) out of bounds — the exact crash class the draft
        // text_tokens_mask fix closes on the eager path. Currently the MTP
        // draft-prefill only reaches this graph with real token ids
        // (draft_model_::canRun rejects prefill inputs; runTargetVerifyForward
        // clears the mask), but that is an invariant chain, not a guard —
        // fail closed instead of relying on it.
        const auto tensor_has_elems = [](const torch::Tensor& tensor) {
            return tensor.defined() && tensor.numel() > 0;
        };
        if (!inputs.multimodal_inputs.multimodal_features.empty()
            || !inputs.multimodal_inputs.mm_extra_input.empty()
            || tensor_has_elems(inputs.multimodal_inputs.mm_features_locs)
            || tensor_has_elems(inputs.embedding_inputs.text_tokens_mask)) {
            return false;
        }
        if (!tryGetRealGraphPrefillSeqLen(inputs, state, observe_fallback)) {
            return false;
        }
        if (mode == CudaGraphCheckMode::FORWARD && isMtpDraftPrefillCudaGraph() && post_forward_logits_fn_) {
            const auto& src_indexes = resolveMtpDraftLmOutputIndexes(inputs);
            if (!isValidMtpDraftLmOutputIndexes(src_indexes, state.current_batch_size)) {
                return false;
            }
        }
        // current_real_graph_seq_len is always *it from lower_bound within capture_range_
        RTP_LLM_LOG_DEBUG("prefill cuda graph replay seq_len key %d", state.current_real_graph_seq_len);
    } else if (!tryGetRealGraphDecodeBatchSize(inputs, state, observe_fallback)) {
        return false;
    }
    const bool can_replay = canReplaySelectedGraph(inputs, state, mode);
    if (!can_replay && isGenerationPrefillCudaGraph()
        && state.generation_prefill_status == GenerationPrefillCudaGraphStatus::NOT_REQUESTED) {
        state.generation_prefill_status = GenerationPrefillCudaGraphStatus::GRAPH_INPUT_SHAPE_MISMATCH;
    }
    return can_replay;
}

void CudaGraphRunner::initKernelInternalMemory() {
    torch::Tensor cu_seqlens =
        torch::zeros({int(max_bs_ + 1)}, torch::TensorOptions(torch::kInt32).device(torch::kCPU)).pin_memory();
    torch::Tensor cu_kv_seqlens =
        torch::zeros({int(max_bs_ + 1)}, torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    auto input_lengths  = capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths;
    auto prefix_lengths = capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths;

    cu_seqlens.slice(0, 1, max_bs_ + 1) = input_lengths.cumsum(0);
    if (prefix_lengths.defined() && prefix_lengths.size(0) > 0) {
        cu_kv_seqlens.slice(0, 1, max_bs_ + 1) = input_lengths.add(prefix_lengths).cumsum(0);
    }
    capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens           = cu_seqlens;
    capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens_device    = cu_seqlens.cuda();
    capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens_device = cu_kv_seqlens.cuda();
    if (!is_prefill_cuda_graph_mode_ && !decode_bucket_inputs_.empty()) {
        decode_bucket_inputs_.back().cu_kv_seqlens_device =
            capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens_device;
    }
    refreshTaggedAttentionInputs(capture_mem_hold_.py_model_inputs_);
}

int CudaGraphRunner::getCurrentRealGraphSize(const CudaGraphState& state) const {
    return is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
}

int CudaGraphRunner::getCurrentRealGraphSeqLen(const CudaGraphState& state) const {
    return state.current_real_graph_seq_len;
}

void CudaGraphRunner::initCaptureAttentionInputs(PyModelInputs& inputs, int max_bs, int num_tokens_per_bs) {
    inputs.attention_inputs.is_target_verify = is_target_verify_;
    inputs.attention_inputs.is_draft_extend  = role_ == CudaGraphRole::MTP_DRAFT_PREFILL;
    inputs.attention_inputs.is_prefill       = is_prefill_cuda_graph_mode_ || is_target_verify_;
    // GraphRunner owns the captured input object.  The Python FMHA factory
    // prepares only attention tags and cannot mark PLE/QSA side regions.
    // Set the mode here so refreshTaggedAttentionInputs propagates it to every
    // region before the first warmup forward and all subsequent graph copies.
    inputs.attention_inputs.is_cuda_graph = true;
    if (is_target_verify_ && linear_replay_group_count_ > 0) {
        // Capture against the real pools without touching a request's state.
        inputs.attention_inputs.linear_replay =
            LinearReplayInputs::allocateInactive(max_bs_, linear_replay_group_count_);
    }

    // input_lengths [batch_size, int32] (decode only)
    inputs.attention_inputs.input_lengths         = torch::full({int(max_bs_)}, num_tokens_per_bs_, options_cpu_int32_);
    inputs.attention_inputs.input_lengths         = inputs.attention_inputs.input_lengths.pin_memory();
    inputs.attention_inputs.input_lengths_device  = inputs.attention_inputs.input_lengths.cuda();
    inputs.attention_inputs.mtp_indexer_seed_rows = torch::zeros({int(max_bs_)}, options_cuda_int32_);
    // sequence_lengths [batch_size, int32] (decode only)
    // sequence_length should in pinned memory
    inputs.attention_inputs.sequence_lengths = torch::ones({int(max_bs_)}, options_cpu_int32_);
    inputs.attention_inputs.sequence_lengths.fill_(max_seq_len_ - num_tokens_per_bs - 1);
    inputs.attention_inputs.sequence_lengths = inputs.attention_inputs.sequence_lengths.pin_memory();

    // Allocate combo_position_ids capture buffer only when the model actually uses
    // combo position ids (Mrope etc.). The factor is sourced from the C++ rope_config
    // by PyWrappedModel — 0 means "no combo_position_ids" and the buffer stays unset
    // (non-Mrope models pay zero memory and the captured graph never references it).
    if (position_id_len_factor_ > 0) {
        const int64_t position_token_capacity =
            isGenerationPrefillCudaGraph() ? max_num_token_ : static_cast<int64_t>(max_bs_) * num_tokens_per_bs_;
        inputs.combo_position_ids =
            torch::ones({position_token_capacity * position_id_len_factor_}, options_cuda_int32_);
        inputs.attention_inputs.combo_position_ids = inputs.combo_position_ids;
    }

    const int64_t max_blocks = max_kernel_block_table_width_;
    // kv_cache_kernel_block_id_device [batch_size, block_num]
    inputs.attention_inputs.kv_cache_kernel_block_id_device =
        torch::zeros({int(max_bs_), max_blocks}, options_cuda_int32_);

    inputs.attention_inputs.kv_cache_kernel_block_id =
        torch::zeros({int(max_bs_), max_blocks}, options_cpu_int32_).pin_memory();

    // Target verify keeps multi-token attention geometry while selecting
    // graphs by batch.
    // Plain one-token decode must leave prefix_lengths undefined.
    if (is_target_verify_) {
        inputs.attention_inputs.prefix_lengths =
            torch::full({int(max_bs_)}, max_seq_len_ - num_tokens_per_bs_, options_cpu_int32_).pin_memory();
        inputs.attention_inputs.prefix_lengths_device = inputs.attention_inputs.prefix_lengths.cuda();
    } else if (is_prefill_cuda_graph_mode_) {
        // MTP draft keeps its historical ROCm prefix shape. Generation prefill
        // remains no-prefix on both platforms; ROCm selects the
        // dedicated AiterPrefillImplTriton backend for that layout.
#if USING_ROCM
        const int prefix_init = isMtpDraftPrefillCudaGraph() ? max_seq_len_ : 0;
#else
        const int prefix_init = 0;
#endif
        inputs.attention_inputs.prefix_lengths =
            torch::full({int(max_bs_)}, prefix_init, options_cpu_int32_).pin_memory();
        inputs.attention_inputs.prefix_lengths_device = inputs.attention_inputs.prefix_lengths.cuda();
    } else {
        // Decode CUDA graph mode: prefix_lengths should be empty tensor
        inputs.attention_inputs.prefix_lengths = torch::empty({0}, options_cpu_int32_).pin_memory();
    }
    // padding_offset [max_num_token_, int32] (for attention padding)
    const int64_t padding_offset_capacity =
        isGenerationPrefillCudaGraph() ? max_num_token_ : static_cast<int64_t>(max_seq_len_) * max_bs_;
    if (isGenerationPrefillCudaGraph()) {
        generation_prefill_cuda_graph_padding_offset_host_ =
            torch::zeros({padding_offset_capacity}, options_cpu_int32_).pin_memory();
        inputs.attention_inputs.padding_offset = torch::zeros({padding_offset_capacity}, options_cuda_int32_);
    } else {
        inputs.attention_inputs.padding_offset = torch::zeros({padding_offset_capacity}, options_cpu_int32_);
        inputs.attention_inputs.padding_offset = inputs.attention_inputs.padding_offset.pin_memory();
    }
    inputs.attention_inputs.dtype       = model_data_type_;
    inputs.attention_inputs.is_s_padded = true;
    auto sequence_lengths_plus_1        = inputs.attention_inputs.sequence_lengths.add(1).pin_memory();
    inputs.attention_inputs.sequence_lengths_plus_1_device = sequence_lengths_plus_1.cuda();
    // Step=1 is intentional: when num_tokens_per_bs_ > 1 (target verify), is_prefill is set to true
    // so the factory selects PREFILL impls (which use cu_seqlens, not decode_cu_seqlens).
    // XQADecodeImpl/XQAWrapper (the consumers of decode_cu_seqlens_host) are never reached in that path.
    inputs.attention_inputs.decode_cu_seqlens_device =
        torch::arange(0, max_bs_ + 1, 1, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
    inputs.attention_inputs.decode_cu_seqlens = torch::arange(0, max_bs_ + 1, 1, options_cpu_int32_).pin_memory();

    inputs.attention_inputs_by_tag.clear();
    if (kv_cache_group_tags_.size() > 1) {
        for (size_t group_id = 0; group_id < kv_cache_group_tags_.size(); ++group_id) {
            auto tagged_inputs = inputs.attention_inputs;
            if (group_id > 0) {
                tagged_inputs.kv_cache_kernel_block_id_device =
                    torch::zeros({int(max_bs_), max_blocks}, options_cuda_int32_);
                tagged_inputs.kv_cache_kernel_block_id =
                    torch::zeros({int(max_bs_), max_blocks}, options_cpu_int32_).pin_memory();
            }
            const auto [it, inserted] =
                inputs.attention_inputs_by_tag.emplace(kv_cache_group_tags_[group_id], std::move(tagged_inputs));
            (void)it;
            RTP_LLM_CHECK_WITH_INFO(
                inserted, "duplicate CUDA graph KV cache tag=%s", kv_cache_group_tags_[group_id].c_str());
        }
    }

    if (!is_prefill_cuda_graph_mode_ && !decode_capture_buckets_.empty()) {
        decode_bucket_inputs_.resize(decode_capture_buckets_.size());
        for (size_t idx = 0; idx < decode_capture_buckets_.size(); ++idx) {
            auto& dst = decode_bucket_inputs_[idx];
            if (idx + 1 == decode_capture_buckets_.size()) {
                dst.sequence_lengths               = inputs.attention_inputs.sequence_lengths;
                dst.sequence_lengths_plus_1_device = inputs.attention_inputs.sequence_lengths_plus_1_device;
                dst.prefix_lengths                 = inputs.attention_inputs.prefix_lengths;
                dst.prefix_lengths_device          = inputs.attention_inputs.prefix_lengths_device;
                continue;
            }
            const int bucket_seq_len = decode_capture_buckets_[idx].seq_len;
            dst.sequence_lengths =
                torch::full({int(max_bs_)}, std::max(0, bucket_seq_len - num_tokens_per_bs - 1), options_cpu_int32_)
                    .pin_memory();
            dst.sequence_lengths_plus_1_device = dst.sequence_lengths.add(1).cuda();
            if (is_target_verify_) {
                dst.prefix_lengths =
                    torch::full({int(max_bs_)}, std::max(0, bucket_seq_len - num_tokens_per_bs_), options_cpu_int32_)
                        .pin_memory();
                dst.prefix_lengths_device      = dst.prefix_lengths.cuda();
                torch::Tensor cu_kv            = torch::zeros({int(max_bs_ + 1)}, options_cpu_int32_);
                cu_kv.slice(0, 1, max_bs_ + 1) = inputs.attention_inputs.input_lengths.add(dst.prefix_lengths).cumsum(0);
                dst.cu_kv_seqlens_device       = cu_kv.cuda();
            } else {
                dst.prefix_lengths = torch::empty({0}, options_cpu_int32_).pin_memory();
            }
        }
    }
}

void CudaGraphRunner::initCaptureAttentionInputsPost() {
    auto&         inputs                        = capture_mem_hold_.py_model_inputs_;
    torch::Tensor cuda_graph_prefill_batch_size = torch::ones({1}, options_cuda_int32_);
    // as one batch to capture
    RTP_LLM_CHECK_WITH_INFO(cuda_graph_prefill_batch_size.is_cuda(),
                            "capture_mem_hold_ cuda_graph_prefill_batch_size is not device memory");

    // draft model prefill but not embedding model
    if (isGenerationPrefillCudaGraph()) {
        inputs.attention_inputs.prefill_cuda_graph_copy_params =
            PyPrefillCudaGaphCopyParams{cuda_graph_prefill_batch_size, max_num_token_, int(max_bs_)};
    } else if (num_tokens_per_bs_ > 1 && num_tokens_per_bs_ != max_seq_len_) {
        inputs.attention_inputs.prefill_cuda_graph_copy_params =
            PyPrefillCudaGaphCopyParams{cuda_graph_prefill_batch_size, num_tokens_per_bs_, int(max_bs_)};
    } else {
        inputs.attention_inputs.prefill_cuda_graph_copy_params =
            PyPrefillCudaGaphCopyParams{cuda_graph_prefill_batch_size, max_seq_len_, int(max_bs_)};
    }
    refreshTaggedAttentionInputs(inputs);
}

void CudaGraphRunner::setPositionEncoding(torch::Tensor position_encoding) {
    position_encoding_ = position_encoding;
}

void CudaGraphRunner::setTokenTypeEmbedding(torch::Tensor token_type_embedding) {
    token_type_embedding_ = token_type_embedding;
}

void CudaGraphRunner::setInputEmbeddingScalar(float input_embedding_scalar) {
    input_embedding_scalar_ = input_embedding_scalar;
}

void CudaGraphRunner::initCaptureBertEmbeddingInputs(PyModelInputs& inputs, int max_bs, int max_num_token) {
    auto options_cuda_int32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA).requires_grad(false);
    if (isGenerationPrefillCudaGraph()) {
        // Only generation-prefill uses optional, total-token-sized buffers.
        // Keep the legacy embedding/decode allocation contract unchanged.
        if (position_encoding_.defined() && position_encoding_.numel() > 0) {
            inputs.bert_embedding_inputs.combo_position_ids = torch::zeros({max_num_token}, options_cuda_int32);
            inputs.bert_embedding_inputs.position_encoding  = position_encoding_;
        }
        if (token_type_embedding_.defined() && token_type_embedding_.numel() > 0) {
            inputs.bert_embedding_inputs.combo_tokens_type_ids = torch::zeros({max_num_token}, options_cuda_int32);
            inputs.bert_embedding_inputs.token_type_embedding  = token_type_embedding_;
        }
    } else {
        inputs.bert_embedding_inputs.combo_position_ids    = torch::zeros({max_seq_len_ * max_bs}, options_cuda_int32);
        inputs.bert_embedding_inputs.position_encoding     = position_encoding_;
        inputs.bert_embedding_inputs.combo_tokens_type_ids = torch::zeros({max_seq_len_ * max_bs}, options_cuda_int32);
        inputs.bert_embedding_inputs.token_type_embedding  = token_type_embedding_;
    }

    // input_embedding_scalar: fixed value
    inputs.bert_embedding_inputs.input_embedding_scalar = input_embedding_scalar_;
}

void CudaGraphRunner::logCudaGraphPoolMemory(const char* phase) {
    size_t free_bytes  = 0;
    size_t total_bytes = 0;
    cuda_graph::graphMemGetInfo(&free_bytes, &total_bytes);
    const size_t used_bytes        = total_bytes - free_bytes;
    const size_t pytorch_allocated = cuda_graph::graphAllocatedBytes();
    const size_t pytorch_reserved  = cuda_graph::graphReservedBytes();
    const size_t pool_overhead     = pytorch_reserved > pytorch_allocated ? pytorch_reserved - pytorch_allocated : 0;

    RTP_LLM_LOG_INFO("[CudaGraph Memory][%s] cudaMemGetInfo: used=%zu MiB, free=%zu MiB, total=%zu MiB | "
                     "PyTorch: allocated=%zu MiB, reserved=%zu MiB, pool_overhead=%zu MiB",
                     phase,
                     used_bytes / 1024 / 1024,
                     free_bytes / 1024 / 1024,
                     total_bytes / 1024 / 1024,
                     pytorch_allocated / 1024 / 1024,
                     pytorch_reserved / 1024 / 1024,
                     pool_overhead / 1024 / 1024);
}

void CudaGraphRunner::initCapture() {
    c10::InferenceMode inference_guard(true);

    if (enable_cuda_graph_) {
        RTP_LLM_LOG_INFO("CUDA graph capture is enabled");
        shared_graph_pool_ = cuda_graph::graphPoolHandle();
        if (is_prefill_cuda_graph_mode_) {
            RTP_LLM_LOG_INFO("CUDA graph capture for prefill, num_tokens_per_bs_: %d", num_tokens_per_bs_);
        }
        if (is_prefill_cuda_graph_mode_) {
            capture_range_ = getPrefillSequenceLengthsToCapture();
        } else {
            capture_range_ = getDecodeBatchSizesToCapture();
        }
        max_num_token_ = isGenerationPrefillCudaGraph() ? capture_range_.back() : max_bs_ * num_tokens_per_bs_;

        PyModelInputs inputs;
        // Allocate top-level model inputs here. initCaptureAttentionInputs()
        // owns only attention metadata and must not replace this tensor because
        // the captured graph retains its address.
        inputs.input_ids = torch::zeros({max_num_token_}, options_cuda_int32_);
        if (isMtpDraftPrefillCudaGraph() && post_forward_logits_fn_) {
            inputs.lm_output_indexes = torch::zeros({static_cast<int64_t>(max_bs_)}, options_cuda_int32_);
        }
        if (engram_window_size_ > 0) {
            inputs.engram_token_windows = torch::full({max_num_token_, engram_window_size_}, -1, options_cuda_int32_);
        }
        // input_hidden_size_ is the configured width of one input_hiddens row.
        // It defaults to hidden_size * hc_mult, may be model-overridden for a
        // regular MTP graph, and is Python-overridden for a DSpARK draft graph.
        // Never recompute it from the HC width here.
        if (isGenerationPrefillCudaGraph()) {
            // Generation prefill consumes token ids and builds its
            // embeddings inside the captured model. input_hiddens is an MTP /
            // DSpARK transport buffer and can be hundreds of MiB for long
            // prompt buckets, so do not allocate it for this role.
            inputs.input_hiddens = torch::empty({0}, options_cuda_float_);
        } else {
            RTP_LLM_CHECK_WITH_INFO(
                input_hidden_size_ > 0, "CUDA graph input_hidden_size must be positive, got %zu", input_hidden_size_);
            inputs.input_hiddens =
                torch::zeros({max_num_token_, static_cast<int64_t>(input_hidden_size_)}, options_cuda_float_);
        }
        // Setup attention inputs using the extracted function
        initCaptureAttentionInputs(inputs, max_bs_, num_tokens_per_bs_);

        // The eager datatype-probe forward runs before per-bucket graph
        // inputs are created. Give it the same valid no-prefix sentinel
        // layout as the largest bucket. Every block-table entry remains zero,
        // which is the allocator-reserved dummy page and can never belong to a
        // request.
        if (isGenerationPrefillCudaGraph()) {
            RTP_LLM_CHECK_WITH_INFO(max_bs_ == static_cast<size_t>(generation_prefill_cuda_graph_max_requests_ + 1),
                                    "generation prefill CUDA graph backend capacity mismatch: max_bs=%zu Bmax=%d",
                                    max_bs_,
                                    generation_prefill_cuda_graph_max_requests_);
            inputs.attention_inputs.input_lengths.zero_();
            inputs.attention_inputs.input_lengths[generation_prefill_cuda_graph_max_requests_] = max_num_token_;
            inputs.attention_inputs.input_lengths_device.copy_(inputs.attention_inputs.input_lengths, false);
            inputs.attention_inputs.prefix_lengths.zero_();
            inputs.attention_inputs.prefix_lengths_device.zero_();
            inputs.attention_inputs.padding_offset.fill_(generation_prefill_cuda_graph_max_requests_ * max_num_token_);
            inputs.attention_inputs.context_total_kv_length = max_num_token_;

            auto install_dummy_rows = [](PyAttentionInputs& attn_inputs) {
                attn_inputs.kv_cache_kernel_block_id.zero_();
                attn_inputs.kv_cache_kernel_block_id_device.zero_();
            };
            if (inputs.attention_inputs_by_tag.empty()) {
                install_dummy_rows(inputs.attention_inputs);
            } else {
                for (const auto& tag : kv_cache_group_tags_) {
                    install_dummy_rows(inputs.attention_inputs_by_tag.at(tag));
                }
            }
            refreshTaggedAttentionInputs(inputs);
        }

        // Setup BertEmbedding inputs using the extracted function
        initCaptureBertEmbeddingInputs(inputs, max_bs_, max_num_token_);

        torch::Tensor output;
        capture_mem_hold_ = CaptureMemoryHold(output, inputs, is_prefill_cuda_graph_mode_);
        initKernelInternalMemory();

        // get real output data type (params already prepared in attn impl __init__/create_params)
        py::object     attn_pyobj;
        PyModelOutputs initial_outputs;
        try {
            attn_pyobj = prepareFmhaImpl(capture_mem_hold_.py_model_inputs_, true);
        } catch (const py::error_already_set& e) {
            RTP_LLM_LOG_ERROR("initCapture prepare_fmha_impl failed: %s", e.what());
            throw;
        }
        RTP_LLM_LOG_INFO("initCapture forward for output datatype start");
        try {
            // Distributed model implementations may rendezvous during this
            // eager warmup forward. The flag is scoped so real graph capture
            // and replay never contain that synchronization.
            ScopedEnvFlag                    cuda_graph_warmup("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", "1");
            ScopedCudaGraphWarmupForwardFlag forward_phase;
            initial_outputs = py_forward_method_(capture_mem_hold_.py_model_inputs_, attn_pyobj).cast<PyModelOutputs>();
            if (!py_after_warmup_method_.is_none()) {
                py_after_warmup_method_(capture_mem_hold_.py_model_inputs_);
            }
        } catch (const py::error_already_set& e) {
            RTP_LLM_LOG_ERROR("initCapture forward for output datatype failed with Python exception: %s", e.what());
            throw;
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("initCapture forward for output datatype failed with C++ exception: %s", e.what());
            throw;
        }
        RTP_LLM_LOG_INFO("initCapture forward for output datatype end");
        output = torch::zeros({max_num_token_, hidden_size_}, options_cuda_float_);
        capture_mem_hold_.setHiddenStates(output);
        if (post_forward_logits_fn_) {
            ScopedEnvFlag                    cuda_graph_warmup("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", "1");
            ScopedCudaGraphWarmupForwardFlag forward_phase;
            active_capture_lm_output_indexes_ = capture_mem_hold_.py_model_inputs_.lm_output_indexes;
            active_capture_selected_hidden_.reset();
            struct ActiveCaptureResetGuard {
                torch::Tensor& indexes;
                torch::Tensor& selected_hidden;
                ~ActiveCaptureResetGuard() {
                    indexes.reset();
                    selected_hidden.reset();
                }
            } reset_guard{active_capture_lm_output_indexes_, active_capture_selected_hidden_};

            const int expected_logits_rows =
                (isMtpDraftPrefillCudaGraph() && active_capture_lm_output_indexes_.defined()
                 && active_capture_lm_output_indexes_.numel() > 0) ?
                    static_cast<int>(active_capture_lm_output_indexes_.numel()) :
                    max_num_token_;
            std::vector<int64_t> logits_sizes;
            at::TensorOptions    logits_options;
            std::vector<int64_t> token_ids_sizes;
            at::TensorOptions    token_ids_options;
            {
                auto initial_logits = post_forward_logits_fn_(output);
                RTP_LLM_CHECK_WITH_INFO(initial_logits.defined() && initial_logits.dim() == 2
                                            && initial_logits.size(0) == expected_logits_rows,
                                        "CUDA graph post-forward logits must be rank 2 with %d rows",
                                        expected_logits_rows);
                logits_sizes   = initial_logits.sizes().vec();
                logits_options = initial_logits.options();
                if (post_forward_token_ids_fn_) {
                    auto initial_token_ids = post_forward_token_ids_fn_(initial_logits);
                    RTP_LLM_CHECK_WITH_INFO(initial_token_ids.defined() && initial_token_ids.dim() == 2
                                                && initial_token_ids.size(0) == expected_logits_rows
                                                && initial_token_ids.size(1) == 1
                                                && initial_token_ids.scalar_type() == torch::kInt32,
                                            "CUDA graph post-forward token_ids must be [rows, 1] int32");
                    token_ids_sizes   = initial_token_ids.sizes().vec();
                    token_ids_options = initial_token_ids.options();
                }
            }
            // Drop initial_logits before allocating the single shared runner logits buffer so
            // initCapture never holds two [max_tokens, vocab] allocations at once.
            capture_mem_hold_.setLmHeadLogits(torch::zeros(logits_sizes, logits_options));
            if (post_forward_token_ids_fn_) {
                capture_mem_hold_.setLmHeadTokenIds(torch::zeros(token_ids_sizes, token_ids_options));
            }
            if (active_capture_selected_hidden_.defined()) {
                RTP_LLM_CHECK_WITH_INFO(active_capture_selected_hidden_.dim() == 2
                                            && active_capture_selected_hidden_.size(0) == expected_logits_rows,
                                        "CUDA graph post-forward selected hidden must be rank 2 with %d rows",
                                        expected_logits_rows);
                const auto hidden_sizes   = active_capture_selected_hidden_.sizes().vec();
                const auto hidden_options = active_capture_selected_hidden_.options();
                active_capture_selected_hidden_.reset();
                capture_mem_hold_.setLmHeadSelectedHidden(torch::zeros(hidden_sizes, hidden_options));
            }
        }
        if (initial_outputs.mtp_target_hidden_states.defined()) {
            RTP_LLM_CHECK_WITH_INFO(initial_outputs.mtp_target_hidden_states.dim() == 2,
                                    "MTP target hidden output must be rank 2, got %ld",
                                    initial_outputs.mtp_target_hidden_states.dim());
            RTP_LLM_CHECK_WITH_INFO(initial_outputs.mtp_target_hidden_states.size(0) == max_num_token_,
                                    "MTP target hidden output rows mismatch graph capacity: %ld != %d",
                                    initial_outputs.mtp_target_hidden_states.size(0),
                                    max_num_token_);
            capture_mem_hold_.setMtpTargetHiddenStates(torch::zeros_like(initial_outputs.mtp_target_hidden_states));
        }
        initCaptureAttentionInputsPost();
        logCudaGraphPoolMemory("before_capture");

        if (is_prefill_cuda_graph_mode_) {
            RTP_LLM_CHECK_WITH_INFO(isEmbeddingStylePrefillCudaGraph() || isMtpDraftPrefillCudaGraph()
                                        || isGenerationPrefillCudaGraph(),
                                    "prefill cuda graph: unsupported graph role");
            capturePrefill();
        } else {
            captureDecode();
        }
        warmUpCapturedGraphs();
        logCudaGraphPoolMemory("after_capture");
    } else {
        initKernelInternalMemory();
        RTP_LLM_LOG_INFO("CUDA graph capture is not enabled, skipping initialization");
    }
}

void CudaGraphRunner::replayGraph(int64_t key) {
    try {
        retryOnceOnTorchCudaOom(
            [&]() { graph_instances_[key].graph_.replay(); },
            [&](const std::exception& exception) {
                RTP_LLM_LOG_WARNING("[GPU Graph Replay] OOM, empty torch cache and retry once: key=%lld mode=%s "
                                    "target_verify=%d error=%s",
                                    static_cast<long long>(key),
                                    is_prefill_cuda_graph_mode_ ? "prefill" : "decode",
                                    is_target_verify_,
                                    exception.what());
                if (metrics_reporter_) {
                    reportKmonMetric(
                        metrics_reporter_, 1, "rtp_llm_cuda_graph_replay_oom_retry_qps", kmonitor::MetricType::QPS);
                }
                cuda_graph::graphEmptyCache();
            });
    } catch (const std::exception& exception) {
        (void)exception;
#if USING_ROCM
        if (isTorchCudaOom(exception)) {
            RTP_LLM_LOG_WARNING("[GPU Graph Replay] OOM, allocator cache recovery is unavailable on ROCm; "
                                "not retrying: key=%lld mode=%s target_verify=%d error=%s",
                                static_cast<long long>(key),
                                is_prefill_cuda_graph_mode_ ? "prefill" : "decode",
                                is_target_verify_,
                                exception.what());
        }
#endif
        throw;
    }
}

void CudaGraphRunner::captureOneGraphInstance(int64_t key, const char* key_type) {
    auto inputs = graph_instances_[key].mem_hold_.py_model_inputs_;

    size_t pre_capture_reserved = cuda_graph::graphReservedBytes();

    // WarmUp twice (params already prepared in attn impl __init__/create_params when instance was created)
    RTP_LLM_LOG_INFO("WarmUp for %s %lld start.", key_type, static_cast<long long>(key));
    auto attn_pyobj                   = graph_instances_[key].mem_hold_.attn_pyobj_;
    active_capture_lm_output_indexes_ = graph_instances_[key].mem_hold_.py_model_inputs_.lm_output_indexes;
    active_capture_selected_hidden_.reset();
    struct ActiveCaptureInstanceGuard {
        torch::Tensor& indexes;
        torch::Tensor& selected_hidden;
        ~ActiveCaptureInstanceGuard() {
            indexes.reset();
            selected_hidden.reset();
        }
    } active_capture_guard{active_capture_lm_output_indexes_, active_capture_selected_hidden_};
    try {
        // Run the same backend that will be captured for this exact key.  In
        // particular, static torch.compile/Triton specializations must be
        // materialized before graphCaptureBegin rather than during capture.
        ScopedEnvFlag                    cuda_graph_warmup("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", "1");
        ScopedCudaGraphWarmupForwardFlag forward_phase;
        py_forward_method_(inputs, attn_pyobj);
        if (!py_after_warmup_method_.is_none()) {
            py_after_warmup_method_(inputs);
        }
        if (post_forward_logits_fn_) {
            auto warm_logits = post_forward_logits_fn_(graph_instances_[key].mem_hold_.decoder_layer_hidden_states_);
            if (post_forward_token_ids_fn_) {
                (void)post_forward_token_ids_fn_(warm_logits);
            }
            active_capture_selected_hidden_.reset();
        }
        py_forward_method_(inputs, attn_pyobj);
        if (!py_after_warmup_method_.is_none()) {
            py_after_warmup_method_(inputs);
        }
        if (post_forward_logits_fn_) {
            auto warm_logits = post_forward_logits_fn_(graph_instances_[key].mem_hold_.decoder_layer_hidden_states_);
            if (post_forward_token_ids_fn_) {
                (void)post_forward_token_ids_fn_(warm_logits);
            }
            active_capture_selected_hidden_.reset();
        }
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("WarmUp forward failed for %s %lld: %s", key_type, static_cast<long long>(key), e.what());
        throw;
    }
    RTP_LLM_LOG_INFO("WarmUp for %s %lld successfully.", key_type, static_cast<long long>(key));

    {
        // sync before capture
        cuda_graph::graphDeviceSynchronize();

        CudaGraphStreamLife stream_life(capture_stream_);
        auto&               graph               = graph_instances_[key].graph_;
        std::string         output_dot_filename = "";
        if (enable_cuda_graph_debug_mode_) {
            graph.enable_debug_mode();
            std::string key_type_str = std::string(key_type);
            std::replace(key_type_str.begin(), key_type_str.end(), ' ', '_');
            std::replace(key_type_str.begin(), key_type_str.end(), '/', '_');
            output_dot_filename = "cuda_graph_tokens" + std::to_string(num_tokens_per_bs_) + "_" + key_type_str + "_"
                                  + std::to_string(key) + "_visualization.dot";
            RTP_LLM_LOG_INFO("CUDA Graph debug mode enabled, output file: %s", output_dot_filename.c_str());
        }
        RTP_LLM_LOG_INFO("Capture for %s %lld begin.", key_type, static_cast<long long>(key));
        PyModelOutputs outputs;
        auto           collectives = py::module_::import("rtp_llm.models_py.distributed.all_reduce");
        collectives.attr("begin_graph_capture")();
        try {
            // From this point until finish_capture_session() returns, an
            // exception cannot be treated as a recoverable eager fallback.
            // PyTorch does not provide a reliable allocator/generator rollback
            // for a failed capture body.
            capture_session_may_be_dirty_.store(true, std::memory_order_release);
            cuda_graph::graphCaptureBegin(graph, shared_graph_pool_);
            cuda_graph::GraphNcclCaptureContext capture_ctx;
            CudaGraphCaptureGuard               capture_guard(&capture_ctx);
            try {
                auto py_outputs_obj = py_forward_method_(inputs, attn_pyobj);
                outputs             = py_outputs_obj.cast<PyModelOutputs>();
            } catch (const py::error_already_set& e) {
                RTP_LLM_LOG_ERROR(
                    "Capture forward failed for %s %lld: %s", key_type, static_cast<long long>(key), e.what());
                throw;
            }
            graph_instances_[key].mem_hold_.decoder_layer_hidden_states_.copy_(outputs.hidden_states);
            auto& mtp_target_hidden_states = graph_instances_[key].mem_hold_.mtp_target_hidden_states_;
            RTP_LLM_CHECK_WITH_INFO(mtp_target_hidden_states.defined() == outputs.mtp_target_hidden_states.defined(),
                                    "MTP target hidden output presence changed during CUDA graph capture");
            if (mtp_target_hidden_states.defined()) {
                RTP_LLM_CHECK_WITH_INFO(mtp_target_hidden_states.sizes() == outputs.mtp_target_hidden_states.sizes(),
                                        "MTP target hidden output shape changed during CUDA graph capture");
                mtp_target_hidden_states.copy_(outputs.mtp_target_hidden_states);
            }
            if (post_forward_logits_fn_) {
                auto graph_logits =
                    post_forward_logits_fn_(graph_instances_[key].mem_hold_.decoder_layer_hidden_states_);
                graph_instances_[key].mem_hold_.lm_head_logits_.copy_(graph_logits);
                if (post_forward_token_ids_fn_) {
                    auto graph_token_ids = post_forward_token_ids_fn_(graph_logits);
                    graph_instances_[key].mem_hold_.lm_head_token_ids_.copy_(graph_token_ids);
                }
                if (graph_instances_[key].mem_hold_.lm_head_selected_hidden_.defined()) {
                    RTP_LLM_CHECK_WITH_INFO(active_capture_selected_hidden_.defined(),
                                            "CUDA graph post-forward selected hidden missing during capture");
                    graph_instances_[key].mem_hold_.lm_head_selected_hidden_.copy_(active_capture_selected_hidden_);
                    active_capture_selected_hidden_.reset();
                }
            }
            graph.capture_end();
            collectives.attr("end_graph_capture")();
        } catch (...) {
            // Failed capture/registration cannot replay. Restore only local
            // admission; never introduce another collective during unwinding.
            collectives.attr("abort_graph_capture")();
            throw;
        }
        if (!py_after_capture_method_.is_none()) {
            py_after_capture_method_(key, inputs);
        }
        // Keep the dirty guard armed after capture_end(). finish_capture_session()
        // and the first replay still own graph/allocator state that cannot be
        // rolled back safely on failure. capturePrefill()/captureDecode() clear
        // the guard only after both phases complete successfully.

        if (enable_cuda_graph_debug_mode_) {
            RTP_LLM_LOG_INFO("Calling debug_dump to generate: %s", output_dot_filename.c_str());
            graph.debug_dump(output_dot_filename.c_str());
            RTP_LLM_LOG_INFO("debug_dump completed for: %s", output_dot_filename.c_str());
        }

        size_t post_capture_reserved = cuda_graph::graphReservedBytes();
        size_t graph_pool_delta =
            post_capture_reserved > pre_capture_reserved ? post_capture_reserved - pre_capture_reserved : 0;
        RTP_LLM_LOG_INFO("[CudaGraph Memory] captured %s %lld: pool_delta=%zu MiB, total_reserved=%zu MiB",
                         key_type,
                         static_cast<long long>(key),
                         graph_pool_delta / 1024 / 1024,
                         post_capture_reserved / 1024 / 1024);
    }
}

void CudaGraphRunner::replayAndSyncCheck(int64_t key, const char* key_type) {
    RTP_LLM_LOG_INFO("replay start check for %s %lld", key_type, static_cast<long long>(key));
    const bool keep_raw_graph = shouldKeepRawCudaGraph();
    if (!keep_raw_graph) {
        cuda_graph::graphUpload(graph_instances_[key].graph_, cuda_graph::graphGetCurrentStream());
    }
    replayGraph(key);
    if (keep_raw_graph) {
        // When keep_graph=true (debug or merged verify+prefill mode), replay() performs on-demand
        // instantiation before raw_cuda_graph_exec() becomes valid.
        cuda_graph::graphUpload(graph_instances_[key].graph_, cuda_graph::graphGetCurrentStream());
    }
    graph_instances_[key].is_captured_ = true;
    cuda_graph::graphDeviceSynchronize();
    RTP_LLM_LOG_INFO("replay end check for %s %lld", key_type, static_cast<long long>(key));
}

void CudaGraphRunner::warmUpCapturedGraphs() {
    std::vector<int64_t> keys;
    keys.reserve(graph_instances_.size());
    for (const auto& [key, instance] : graph_instances_) {
        if (instance.is_captured_) {
            keys.push_back(key);
        }
    }
    if (keys.empty()) {
        return;
    }
    std::sort(keys.begin(), keys.end());
    // Keep the fail-closed dirty guard armed while replaying all captured
    // instances so an execution failure never tears down an in-flight graph.
    capture_session_may_be_dirty_.store(true, std::memory_order_release);
    const auto stream = cuda_graph::graphGetCurrentStream();
    for (const int64_t key : keys) {
        cuda_graph::graphUpload(graph_instances_.at(key).graph_, stream);
    }
    for (const int64_t key : keys) {
        replayGraph(key);
    }
    cuda_graph::graphDeviceSynchronize();
    capture_session_may_be_dirty_.store(false, std::memory_order_release);
    RTP_LLM_LOG_INFO("[CudaGraph Warmup] uploaded and replayed %zu captured %s graph instances",
                     keys.size(),
                     is_prefill_cuda_graph_mode_ ? "prefill" : "decode");
}

void CudaGraphRunner::prepareCaptureInputs(PyModelInputs& inputs,
                                           int            batch_size,
                                           int            seq_len_or_tokens,
                                           int            bucket_idx) {
    // Common slice operations for input_ids and padding_offset
    inputs.attention_inputs.is_prefill       = is_prefill_cuda_graph_mode_ || is_target_verify_;
    inputs.attention_inputs.is_target_verify = is_target_verify_;
    inputs.attention_inputs.is_draft_extend  = role_ == CudaGraphRole::MTP_DRAFT_PREFILL;
    inputs.attention_inputs.is_cuda_graph    = true;
    // Request-lane MTP draft prefill has fixed lanes per captured request,
    // while each graph key captures only its own request capacity.
    const int token_slice_len = seq_len_or_tokens;
    inputs.input_ids          = capture_mem_hold_.py_model_inputs_.input_ids.slice(0, 0, token_slice_len);
    if (capture_mem_hold_.py_model_inputs_.lm_output_indexes.defined()) {
        inputs.lm_output_indexes = capture_mem_hold_.py_model_inputs_.lm_output_indexes.slice(0, 0, batch_size);
    }
    if (engram_window_size_ > 0) {
        inputs.engram_token_windows =
            capture_mem_hold_.py_model_inputs_.engram_token_windows.slice(0, 0, token_slice_len);
    }
    if (isGenerationPrefillCudaGraph()) {
        // Generation prefill builds embeddings from input_ids. Keep this
        // transport-only tensor empty, matching initCapture(), instead of
        // relying on an oversized slice of an empty tensor being clamped.
        inputs.input_hiddens = capture_mem_hold_.py_model_inputs_.input_hiddens;
    } else {
        inputs.input_hiddens = capture_mem_hold_.py_model_inputs_.input_hiddens.slice(0, 0, token_slice_len);
    }
    inputs.attention_inputs.input_lengths =
        capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths.slice(0, 0, batch_size);
    inputs.attention_inputs.mtp_indexer_seed_rows =
        capture_mem_hold_.py_model_inputs_.attention_inputs.mtp_indexer_seed_rows.slice(0, 0, batch_size);
    if (capture_mem_hold_.py_model_inputs_.attention_inputs.linear_replay) {
        inputs.attention_inputs.linear_replay =
            capture_mem_hold_.py_model_inputs_.attention_inputs.linear_replay->slice(0, batch_size);
    }
    inputs.attention_inputs.input_lengths_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths_device.slice(0, 0, batch_size);
    inputs.attention_inputs.padding_offset =
        capture_mem_hold_.py_model_inputs_.attention_inputs.padding_offset.slice(0, 0, seq_len_or_tokens);

    const bool has_decode_bucket =
        !is_prefill_cuda_graph_mode_ && bucket_idx >= 0 && static_cast<size_t>(bucket_idx) < decode_capture_buckets_.size();
    const DecodeBucketAttentionInputs* bucket_len_inputs =
        (has_decode_bucket && static_cast<size_t>(bucket_idx) < decode_bucket_inputs_.size()) ?
            &decode_bucket_inputs_[bucket_idx] :
            nullptr;
    const int64_t block_table_width =
        has_decode_bucket ? decode_capture_buckets_[bucket_idx].kernel_block_table_width : max_kernel_block_table_width_;
    auto sliceBlockTable = [batch_size, block_table_width, this](const torch::Tensor& cap_table) {
        if (!cap_table.defined()) {
            return torch::Tensor();
        }
        if (block_table_width == max_kernel_block_table_width_) {
            return cap_table.slice(0, 0, batch_size);
        }
        const int64_t total_elems = static_cast<int64_t>(batch_size) * block_table_width;
        return cap_table.view({-1}).slice(0, 0, total_elems).view({batch_size, block_table_width});
    };

    // Common slice operations for attention inputs
    const auto& src_prefix_lengths =
        bucket_len_inputs ? bucket_len_inputs->prefix_lengths : capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths;
    const auto& src_prefix_lengths_device =
        bucket_len_inputs ? bucket_len_inputs->prefix_lengths_device :
                            capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths_device;
    if (src_prefix_lengths.defined()) {
        if (src_prefix_lengths.size(0) > 0) {
            inputs.attention_inputs.prefix_lengths        = src_prefix_lengths.slice(0, 0, batch_size);
            inputs.attention_inputs.prefix_lengths_device = src_prefix_lengths_device.slice(0, 0, batch_size);
        } else {
            // For decode CUDA graph mode: prefix_lengths is empty tensor
            inputs.attention_inputs.prefix_lengths = src_prefix_lengths;
        }
    }
    const auto& src_sequence_lengths =
        bucket_len_inputs ? bucket_len_inputs->sequence_lengths :
                            capture_mem_hold_.py_model_inputs_.attention_inputs.sequence_lengths;
    inputs.attention_inputs.sequence_lengths = src_sequence_lengths.slice(0, 0, batch_size);
    if (capture_mem_hold_.py_model_inputs_.combo_position_ids.defined()) {
        // Generation-prefill graphs are keyed by token capacity; decode and
        // legacy prefill graphs retain the batch * tokens-per-batch contract.
        const int position_token_count =
            isGenerationPrefillCudaGraph() ? seq_len_or_tokens : batch_size * num_tokens_per_bs_;
        inputs.combo_position_ids = capture_mem_hold_.py_model_inputs_.combo_position_ids.slice(
            0, 0, position_token_count * position_id_len_factor_);
        inputs.attention_inputs.combo_position_ids = inputs.combo_position_ids;
    }

    inputs.attention_inputs.kv_cache_kernel_block_id_device =
        sliceBlockTable(capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device);
    inputs.attention_inputs.kv_cache_kernel_block_id =
        sliceBlockTable(capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id);
    inputs.attention_inputs.kv_cache_block_id_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.defined() ?
            capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.slice(0, 0, batch_size) :
            torch::Tensor();
    inputs.attention_inputs.kv_cache_block_id =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id.defined() ?
            capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id.slice(0, 0, batch_size) :
            torch::Tensor();
    inputs.attention_inputs.cu_seqlens =
        capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.cu_seqlens_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens_device.slice(0, 0, batch_size + 1);
    const auto& src_cu_kv_seqlens_device =
        (bucket_len_inputs && bucket_len_inputs->cu_kv_seqlens_device.defined()) ?
            bucket_len_inputs->cu_kv_seqlens_device :
            capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens_device;
    inputs.attention_inputs.cu_kv_seqlens_device = src_cu_kv_seqlens_device.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.decode_cu_seqlens_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.decode_cu_seqlens_device.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.decode_cu_seqlens =
        capture_mem_hold_.py_model_inputs_.attention_inputs.decode_cu_seqlens.slice(0, 0, batch_size + 1);
    const auto& src_seq_lens_plus_1 =
        bucket_len_inputs ? bucket_len_inputs->sequence_lengths_plus_1_device :
                            capture_mem_hold_.py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device;
    inputs.attention_inputs.sequence_lengths_plus_1_device = src_seq_lens_plus_1.slice(0, 0, batch_size);

    inputs.attention_inputs_by_tag.clear();
    for (const auto& [tag, cap_attn] : capture_mem_hold_.py_model_inputs_.attention_inputs_by_tag) {
        auto tagged_inputs                            = inputs.attention_inputs;
        tagged_inputs.kv_cache_kernel_block_id_device = sliceBlockTable(cap_attn.kv_cache_kernel_block_id_device);
        tagged_inputs.kv_cache_kernel_block_id        = sliceBlockTable(cap_attn.kv_cache_kernel_block_id);
        tagged_inputs.kv_cache_block_id_device        = cap_attn.kv_cache_block_id_device.defined() ?
                                                             cap_attn.kv_cache_block_id_device.slice(0, 0, batch_size) :
                                                             torch::Tensor();
        if (cap_attn.kv_cache_block_id.defined()) {
            tagged_inputs.kv_cache_block_id = cap_attn.kv_cache_block_id.slice(0, 0, batch_size);
        }
        inputs.attention_inputs_by_tag.emplace(tag, std::move(tagged_inputs));
    }

    // Common direct assignments (no slice needed)
    inputs.attention_inputs.dtype       = capture_mem_hold_.py_model_inputs_.attention_inputs.dtype;
    inputs.bert_embedding_inputs        = capture_mem_hold_.py_model_inputs_.bert_embedding_inputs;
    inputs.attention_inputs.is_s_padded = true;
    refreshTaggedAttentionInputs(inputs);
}

CaptureMemoryHold CudaGraphRunner::createCaptureMemoryHold(PyModelInputs& inputs, int tokens_count) {
    // only when prefill or target model score phase, the num_tokens_per_bs_ > 1
    CaptureMemoryHold hold(capture_mem_hold_.decoder_layer_hidden_states_.slice(0, 0, tokens_count),
                           inputs,
                           is_prefill_cuda_graph_mode_ || num_tokens_per_bs_ > 1);
    if (capture_mem_hold_.mtp_target_hidden_states_.defined()) {
        hold.setMtpTargetHiddenStates(capture_mem_hold_.mtp_target_hidden_states_.slice(0, 0, tokens_count));
    }
    if (capture_mem_hold_.lm_head_logits_.defined()) {
        const int64_t logits_rows = (isMtpDraftPrefillCudaGraph() && inputs.lm_output_indexes.defined()
                                     && inputs.lm_output_indexes.numel() > 0) ?
                                        inputs.lm_output_indexes.numel() :
                                        static_cast<int64_t>(tokens_count);
        hold.setLmHeadLogits(capture_mem_hold_.lm_head_logits_.slice(0, 0, logits_rows));
        if (capture_mem_hold_.lm_head_token_ids_.defined()) {
            hold.setLmHeadTokenIds(capture_mem_hold_.lm_head_token_ids_.slice(0, 0, logits_rows));
        }
    }
    if (capture_mem_hold_.lm_head_selected_hidden_.defined()) {
        hold.setLmHeadSelectedHidden(
            capture_mem_hold_.lm_head_selected_hidden_.slice(0, 0, inputs.lm_output_indexes.numel()));
    }
    return hold;
}

CudaGraphRunner* CudaGraphRunner::initializeCapture(std::unique_ptr<CudaGraphRunner> runner) {
    RTP_LLM_CHECK_WITH_INFO(runner != nullptr, "cannot initialize a null CUDA graph runner");
    try {
        runner->initCapture();
    } catch (const std::exception& e) {
        if (runner->captureSessionMayBeDirty()) {
            RTP_LLM_LOG_ERROR("Retaining failed CUDA graph runner during fail-fast initialization because "
                              "destroying a partially captured graph is unsafe");
            (void)runner.release();
            throw DirtyCudaGraphCaptureError(e.what());
        }
        throw;
    } catch (...) {
        if (runner->captureSessionMayBeDirty()) {
            RTP_LLM_LOG_ERROR("Retaining failed CUDA graph runner after an unknown capture error because "
                              "destroying a partially captured graph is unsafe");
            (void)runner.release();
            throw DirtyCudaGraphCaptureError("unknown exception during CUDA graph capture");
        }
        throw;
    }
    return runner.release();
}

}  // namespace rtp_llm
