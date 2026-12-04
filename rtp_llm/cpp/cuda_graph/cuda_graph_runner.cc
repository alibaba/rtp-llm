#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cuda_graph/combo_position_ids_validation.h"
#include "rtp_llm/cpp/cuda_graph/prepared_attention_inputs_guard.h"
#include "rtp_llm/cpp/cuda_graph/generation_prefill_cuda_graph_replay_metadata.h"
#include "rtp_llm/cpp/cuda_graph/prefill_padding_offset_tail.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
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
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/attention_input_metadata.h"
#if (TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9)
#include <c10/util/ScopeExit.h>
#endif
#endif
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
        return is_on("RTP_LLM_STREAM_ASYNC") || is_on("RTP_LLM_MTP_ASYNC_PREPARE")
               || is_on("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
    }();
    return enabled;
}

void callPrepareCudaGraph(py::object attn_pyobj, PyModelInputs& inputs, int valid_request_count) {
    if (!attn_pyobj || attn_pyobj.is_none()) {
        return;
    }

    auto prepare = [valid_request_count](const auto& impl, const auto& attn_inputs) {
        // Opt-in metadata only: do not change the padded MTP/KV-write lengths.
        // Python capture geometry is static; this replay's live count is not.
        if (py::hasattr(impl, "cuda_graph_uses_valid_request_count")
            && impl.attr("cuda_graph_uses_valid_request_count").template cast<bool>()) {
            py::object count = py::int_(valid_request_count);
            if (py::hasattr(impl, "cuda_graph_valid_request_count_device")
                && py::hasattr(impl, "cuda_graph_preparation_in_graph")
                && impl.attr("cuda_graph_preparation_in_graph").template cast<bool>()) {
                count = impl.attr("cuda_graph_valid_request_count_device");
            }
            impl.attr("prepare_cuda_graph")(attn_inputs, py::arg("valid_request_count") = count);
        } else {
            impl.attr("prepare_cuda_graph")(attn_inputs);
        }
    };

    if (inputs.attention_inputs_by_tag.empty()) {
        if (py::hasattr(attn_pyobj, "prepare_cuda_graph")) {
            prepare(attn_pyobj, inputs.attention_inputs);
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
            prepare(impl, it->second);
        }
        return;
    }

    if (py::hasattr(attn_pyobj, "prepare_cuda_graph")) {
        prepare(attn_pyobj, inputs.attention_inputs_by_tag);
    }
}

// Temporary callback views: captured tensors retain their storage and host
// consumers on other backends continue to receive synchronized host mirrors.
PyModelInputs deviceAttentionPrepareView(const PyModelInputs& captured, const torch::Tensor& sequence_lengths) {
    auto view                = captured;
    auto use_device_metadata = [&](PyAttentionInputs& attn) {
        attn.input_lengths            = attn.input_lengths_device;
        attn.prefix_lengths           = attn.prefix_lengths_device;
        attn.cu_seqlens               = attn.cu_seqlens_device;
        attn.decode_cu_seqlens        = attn.decode_cu_seqlens_device;
        attn.kv_cache_kernel_block_id = attn.kv_cache_kernel_block_id_device;
        attn.kv_cache_block_id        = attn.kv_cache_block_id_device;
        if (sequence_lengths.defined()) {
            attn.sequence_lengths = sequence_lengths;
        }
    };
    use_device_metadata(view.attention_inputs);
    for (auto& [tag, attn] : view.attention_inputs_by_tag) {
        use_device_metadata(attn);
    }
    return view;
}

bool cudaGraphBackendFlag(py::handle impl, const char* name) {
    if (!impl || impl.is_none()) {
        return false;
    }
    if (py::isinstance<py::dict>(impl)) {
        const auto impls = py::reinterpret_borrow<py::dict>(impl);
        if (impls.size() == 0) {
            return false;
        }
        for (auto item : impls) {
            if (!cudaGraphBackendFlag(item.second, name)) {
                return false;
            }
        }
        return true;
    }
    return py::hasattr(impl, name) && impl.attr(name).cast<bool>();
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

void addCudaGraphValidRequestCountFill(py::handle impl, CudaGraphPrepareFillParams& params, int count) {
    if (!impl || impl.is_none()) {
        return;
    }
    if (py::isinstance<py::dict>(impl)) {
        for (auto item : py::reinterpret_borrow<py::dict>(impl)) {
            addCudaGraphValidRequestCountFill(item.second, params, count);
        }
    } else if (cudaGraphBackendFlag(impl, "cuda_graph_preparation_in_graph")
               && py::hasattr(impl, "cuda_graph_valid_request_count_device")) {
        auto tensor = impl.attr("cuda_graph_valid_request_count_device").cast<torch::Tensor>();
        RTP_LLM_CHECK_WITH_INFO(tensor.numel() == 1, "CUDA graph live count must be a scalar");
        if (params.region_count < kMaxCudaGraphPrepareFillRegions) {
            addCudaGraphPrepareFillRegion(params, tensor, 0, 1, count);
        } else {
            tensor.fill_(count);
        }
    }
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

}  // namespace

py::object CudaGraphRunner::prepareFmhaImpl(const PyModelInputs& inputs, bool is_cuda_graph, bool* requires_uniform) {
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
    if (!requires_uniform) {
        return py_attn_pyobj_method_(inputs, is_cuda_graph);
    }
    // Keep the Python-owned input alive while reading the contract set during backend preparation.
    auto        prepared = py::cast(inputs, py::return_value_policy::copy);
    auto        impl     = py_attn_pyobj_method_(prepared, is_cuda_graph);
    const auto& result   = prepared.cast<const PyModelInputs&>();
    const auto& tags     = result.attention_inputs_by_tag;
    *requires_uniform    = result.attention_inputs.requires_uniform_verify_lengths
                        || std::any_of(tags.begin(), tags.end(), [](const auto& entry) {
                               return entry.second.requires_uniform_verify_lengths;
                           });
    return impl;
}

bool CudaGraphRunner::supportsDeviceAttentionPreparation(const py::object& impl) const {
    if ((role_ != CudaGraphRole::DECODE && role_ != CudaGraphRole::MTP_DRAFT_PREFILL
         && role_ != CudaGraphRole::TARGET_VERIFY)
        || !impl || impl.is_none()) {
        return false;
    }
    auto supports = [](py::handle backend) {
        return py::hasattr(backend, "supports_device_cuda_graph_inputs")
               && backend.attr("supports_device_cuda_graph_inputs")().cast<bool>();
    };
    if (py::isinstance<py::dict>(impl)) {
        auto impls = impl.cast<py::dict>();
        return !impls.empty()
               && std::all_of(impls.begin(), impls.end(), [&](auto item) { return supports(item.second); });
    }
    if (role_ == CudaGraphRole::MTP_DRAFT_PREFILL) {
        // Bounded MTP draft prefill wrappers (e.g. DraftPrefillGraphReplay) explicitly
        // declare device-only preparation across all of their cache groups.
        return supports(impl);
    }
    // Model-wide mapping planners may read host lengths even when their
    // individual attention implementations only need device metadata.
    return kv_cache_group_tags_.empty() && supports(impl);
}

bool CudaGraphRunner::usesDeviceAttentionPreparation(const PyModelInputs& inputs, const CudaGraphState& state) const {
    const auto graph_idx = is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
    const auto& mem_hold = graph_instances_.at(graph_idx).mem_hold_;
    if (!mem_hold.device_attention_preparation_) {
        return false;
    }
    const int selected_graph_batch_size =
        is_prefill_cuda_graph_mode_ ? static_cast<int>(mem_hold.py_model_inputs_.attention_inputs.input_lengths.numel()) :
                                      state.current_real_graph_bs;
    if (state.current_batch_size > selected_graph_batch_size) {
        return false;
    }
    if (is_prefill_cuda_graph_mode_ || is_target_verify_) {
        const auto& input_lengths  = inputs.attention_inputs.input_lengths;
        const auto& prefix_lengths = inputs.attention_inputs.prefix_lengths;
        const auto& cu_seqlens     = inputs.attention_inputs.cu_seqlens_device;
        const bool  has_device_lengths =
            input_lengths.defined() && input_lengths.is_cuda() && input_lengths.numel() == state.current_batch_size
            && prefix_lengths.defined() && prefix_lengths.is_cuda() && prefix_lengths.numel() == state.current_batch_size
            && cu_seqlens.defined() && cu_seqlens.is_cuda() && cu_seqlens.numel() >= state.current_batch_size + 1;
        if (!has_device_lengths) {
            return false;
        }
        if (is_target_verify_) {
            const auto& cu_kv_seqlens = inputs.attention_inputs.cu_kv_seqlens_device;
            const auto& seq_plus_1    = inputs.attention_inputs.sequence_lengths_plus_1_device;
            if (!cu_kv_seqlens.defined() || !cu_kv_seqlens.is_cuda()
                || cu_kv_seqlens.numel() < state.current_batch_size + 1 || !seq_plus_1.defined()
                || !seq_plus_1.is_cuda() || seq_plus_1.numel() < state.current_batch_size) {
                return false;
            }
            return true;
        }
        if (usesFixedCapacityMtpDraftPrefillCudaGraph()) {
            const auto& captured_padding = mem_hold.py_model_inputs_.attention_inputs.padding_offset;
            const auto& live_padding     = inputs.attention_inputs.padding_offset;
            if (!captured_padding.defined() || !captured_padding.is_cuda() || !live_padding.defined()
                || !live_padding.is_cuda()) {
                return false;
            }
        }
        return true;
    }
    const auto& lengths = inputs.attention_inputs.sequence_lengths;
    return lengths.defined() && lengths.is_cuda() && lengths.numel() == state.current_batch_size;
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

void CudaGraphRunner::prepareInputs(const PyModelInputs&                inputs,
                                    CudaGraphState&                     state,
                                    const AttentionInputMetadataParams* metadata) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputs");
#if USING_CUDA || USING_ROCM
    if (isGenerationPrefillCudaGraph()) {
        prepareInputData(inputs, state);
    }
    prepareAttentionInputsImpl(inputs,
                               state,
                               /*skip_forward_event_sync=*/true,
                               /*copy_input_data=*/!isGenerationPrefillCudaGraph(),
                               metadata);
#else
    prepareInputData(inputs, state);
    prepareAttentionInputs(inputs, state, /*skip_forward_event_sync=*/true);
#endif
}

void CudaGraphRunner::prepareInputData(const PyModelInputs& inputs, CudaGraphState& state, FusedD2DCopyParams* copies) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputData");
    // forward() can prepare token data before attention metadata. Order that
    // first write too when replay and preparation use different CUDA streams.
    if (usesDeviceAttentionPreparation(inputs, state)) {
        forward_event_.block(cuda_graph::graphGetCurrentStream());
    }
    const size_t graph_idx =
        is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
    auto&      py_model_inputs = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    const int  token_num       = is_prefill_cuda_graph_mode_ ? state.current_seq_len : inputs.input_ids.size(0);
    const auto copy            = [copies](const torch::Tensor& src, torch::Tensor& dst, size_t bytes) {
        if (copies && copies->num_copies < MAX_FUSED_D2D_COPIES && src.defined() && dst.defined() && src.numel() > 0
            && src.is_cuda() && dst.is_cuda()) {
            copies->add(src.data_ptr(), dst.data_ptr(), bytes);
        } else {
            optimizedCopyAsync(src, dst, bytes);
        }
    };

    RTP_LLM_CHECK_WITH_INFO(token_num <= py_model_inputs.input_ids.numel(),
                            "input_ids exceed selected CUDA graph capacity: %d > %ld",
                            token_num,
                            py_model_inputs.input_ids.numel());
    copy(inputs.input_ids, py_model_inputs.input_ids, token_num * sizeof(int));
    if (engram_window_size_ > 0) {
        RTP_LLM_CHECK_WITH_INFO(inputs.engram_token_windows.defined() && inputs.engram_token_windows.dim() == 2
                                    && inputs.engram_token_windows.size(0) == token_num
                                    && inputs.engram_token_windows.size(1) == engram_window_size_,
                                "invalid Engram graph history");
        if (!copies) {
            py_model_inputs.engram_token_windows.fill_(-1);
        }
        copy(inputs.engram_token_windows,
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

bool CudaGraphRunner::skipsHostBlockTableMirrorD2H(const CudaGraphState& state) const {
    const int graph_idx = is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
    const auto it       = graph_instances_.find(graph_idx);
    return it != graph_instances_.end() && it->second.mem_hold_.skip_host_block_table_mirror_d2h_;
}

void CudaGraphRunner::prepareAttentionInputs(const PyModelInputs& inputs,
                                             CudaGraphState&      state,
                                             bool                 skip_forward_event_sync) {
    prepareAttentionInputsImpl(inputs, state, skip_forward_event_sync, /*copy_input_data=*/false);
}

void CudaGraphRunner::prepareAttentionInputsImpl(const PyModelInputs&                inputs,
                                                 CudaGraphState&                     state,
                                                 bool                                skip_forward_event_sync,
                                                 bool                                copy_input_data,
                                                 const AttentionInputMetadataParams* metadata) {
    // Captured buffers are created under InferenceMode in initCapture(). Keep
    // preparation self-contained so callers cannot accidentally mutate an
    // inference tensor from normal autograd mode (which PyTorch rejects).
    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs");
    PreparedAttentionInputsGuard prepared_guard(prepared_attention_inputs_);
    const bool                   device_attention_preparation = usesDeviceAttentionPreparation(inputs, state);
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

    if (device_attention_preparation) {
        // This backend only mutates device buffers. Preserve their dependency
        // on the preceding replay without stopping the CPU launch thread.
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(order_forward_event)");
        forward_event_.block(cuda_graph::graphGetCurrentStream());
    } else if (isGenerationPrefillCudaGraph()) {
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
    } else if (!skip_forward_event_sync || !streamAsyncReplayPrepEnabled()) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(wait_forward_event)");
        forward_event_.synchronize();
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

    const size_t graph_idx =
        is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
    auto& py_model_inputs_ = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    // The graph owns this object. Borrow it until the guarded Python call;
    // copying py::object here would change its refcount without the GIL.
    const auto& attn_pyobj           = graph_instances_[graph_idx].mem_hold_.attn_pyobj_;
    const bool  uses_device_metadata = graph_instances_[graph_idx].mem_hold_.uses_device_metadata_;
    const bool  skip_host_bt_mirror =
        uses_device_metadata || graph_instances_[graph_idx].mem_hold_.skip_host_block_table_mirror_d2h_;
    const bool has_tagged_cache = !inputs.attention_inputs_by_tag.empty();
    const int  selected_graph_batch_size =
        is_prefill_cuda_graph_mode_ ? static_cast<int>(py_model_inputs_.attention_inputs.input_lengths.numel()) :
                                       state.current_real_graph_bs;
    const bool has_padded_rows = state.current_batch_size < selected_graph_batch_size;
    // Capacity reuse changes only ownership inside the already captured C rows.
    // Generic target verification keeps its fixed-width dummy requests.
    const int64_t dummy_tokens =
        dspark_capacity_query_width_ != 0 ?
            py_model_inputs_.input_ids.numel() - state.seq_len_sum :
            static_cast<int64_t>(selected_graph_batch_size - state.current_batch_size) * num_tokens_per_bs_;
    if (dspark_capacity_query_width_ != 0) {
        RTP_LLM_CHECK_WITH_INFO(is_target_verify_ && dummy_tokens >= 0
                                    && dummy_tokens
                                           <= static_cast<int64_t>(selected_graph_batch_size - state.current_batch_size)
                                                  * num_tokens_per_bs_,
                                "DSpARK real rows exceed captured request/token capacity");
    }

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
        strided_d2d_copies.add(src.data_ptr(),
                               dst.data_ptr(),
                               geometry.rows,
                               geometry.cols * src.element_size(),
                               src.stride(0) * src.element_size(),
                               dst.stride(0) * dst.element_size());
    };

    // Host block-table mirror refresh. Main's host pipeline guaranteed that
    // the pinned host mirrors reflect the current step before prepare_cuda_graph
    // runs (the host fillParams/plan paths read them). The source table may be
    // CUDA-resident even in the default host pipeline (e.g. the linear-attention
    // regather or the MTP device-state fast path), so a CUDA source becomes an
    // async strided D2H copy that the pre-callPrepareCudaGraph synchronize below
    // waits for; host sources keep main's synchronous row-by-row memcpy.
    bool pending_host_mirror_d2h = false;
    // Records the stream position right after each async mirror D2H enqueue.
    // The consumer wait below synchronizes this event instead of the whole
    // stream, so it never blocks on kernels enqueued after the copies (fills,
    // dummy-row installs) that do not feed the host mirrors.
    torch::Event host_mirror_copy_event = cuda_graph::makeGraphEvent();
    auto         stridedCopyHost        = [&pending_host_mirror_d2h](const torch::Tensor& src,
                                                                               torch::Tensor&       dst) {
        if (!dst.defined() || dst.is_cuda()) {
            return;
        }
        const size_t elem_size = dst.element_size();
        if (!src.defined() || src.numel() <= 0) {
            if (dst.is_contiguous()) {
                std::memset(dst.data_ptr(), 0, static_cast<size_t>(dst.numel()) * elem_size);
            } else {
                dst.zero_();
            }
            return;
        }
        const auto geometry = blockTableCopyGeometry(src, dst);
        // The graph instance is reused across batch sizes. Clear exactly the
        // part not overwritten by this replay so a request that left the batch
        // cannot survive in the host-pinned page table consumed by the next
        // FlashInfer/TRT-LLM plan. Device tables have the same contract above.
        if (dst.dim() < 2) {
            if (geometry.cols < dst.numel()) {
                if (dst.is_contiguous()) {
                    std::memset(reinterpret_cast<char*>(dst.data_ptr()) + static_cast<size_t>(geometry.cols) * elem_size,
                                0,
                                static_cast<size_t>(dst.numel() - geometry.cols) * elem_size);
                } else {
                    dst.view({-1}).narrow(0, geometry.cols, dst.numel() - geometry.cols).zero_();
                }
            }
        } else {
            const bool host_row_contig = dst.stride(1) == 1;
            if (geometry.cols < dst.size(1)) {
                if (host_row_contig) {
                    const size_t dst_stride_bytes = static_cast<size_t>(dst.stride(0)) * elem_size;
                    const size_t tail_bytes       = static_cast<size_t>(dst.size(1) - geometry.cols) * elem_size;
                    const size_t col_offset_bytes = static_cast<size_t>(geometry.cols) * elem_size;
                    char*        base_ptr         = reinterpret_cast<char*>(dst.data_ptr());
                    for (int64_t r = 0; r < dst.size(0); ++r) {
                        std::memset(base_ptr + static_cast<size_t>(r) * dst_stride_bytes + col_offset_bytes, 0, tail_bytes);
                    }
                } else {
                    dst.narrow(1, geometry.cols, dst.size(1) - geometry.cols).zero_();
                }
            }
            if (geometry.rows < dst.size(0)) {
                if (host_row_contig) {
                    const size_t dst_stride_bytes = static_cast<size_t>(dst.stride(0)) * elem_size;
                    const size_t row_bytes        = static_cast<size_t>(geometry.cols) * elem_size;
                    char*        base_ptr         = reinterpret_cast<char*>(dst.data_ptr());
                    for (int64_t r = geometry.rows; r < dst.size(0); ++r) {
                        std::memset(base_ptr + static_cast<size_t>(r) * dst_stride_bytes, 0, row_bytes);
                    }
                } else {
                    dst.narrow(0, geometry.rows, dst.size(0) - geometry.rows).zero_();
                }
            }
        }
        if (geometry.cols == 0 || (src.dim() >= 2 && geometry.rows == 0)) {
            return;
        }
        if (src.is_cuda()) {
            RTP_LLM_PROFILE_SCOPE("stridedCopyHost(D2H)");
            if (src.dim() > 0 && dst.dim() > 0 && dst.is_pinned() && src.dtype() == dst.dtype()
                && src.stride(-1) == 1 && dst.stride(-1) == 1) {
                // Tensor::copy_ stages non-contiguous CPU destinations through
                // a pageable temporary, even when the destination is pinned.
                // Copy rows directly and join the existing mirror event below.
                const size_t row_bytes = geometry.cols * src.element_size();
                cuda_graph::graphMemcpy2DDeviceToHostAsync(
                    dst.data_ptr(),
                    dst.dim() < 2 ? row_bytes : dst.stride(0) * dst.element_size(),
                    src.data_ptr(),
                    src.dim() < 2 ? row_bytes : src.stride(0) * src.element_size(),
                    row_bytes,
                    geometry.rows,
                    reinterpret_cast<void*>(cuda_graph::graphGetCurrentStream().stream()));
            } else if (src.dim() < 2) {
                dst.view({-1})
                    .narrow(0, 0, geometry.cols)
                    .copy_(src.view({-1}).narrow(0, 0, geometry.cols), /*non_blocking=*/true);
            } else {
                dst.narrow(0, 0, geometry.rows)
                    .narrow(1, 0, geometry.cols)
                    .copy_(src.narrow(0, 0, geometry.rows).narrow(1, 0, geometry.cols), /*non_blocking=*/true);
            }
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

    // Clear stale device ranges in one launch before copying the live portions.
#if USING_CUDA || USING_ROCM
    CudaGraphPrepareFillParams fill_params;
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(fused_fill)");
        if (py_model_inputs_.attention_inputs.linear_replay) {
            auto& replay = *py_model_inputs_.attention_inputs.linear_replay;
            // The replay metadata copy below overwrites the live request slots.
            addCudaGraphPrepareFillRegion(
                fill_params, replay.slot_ids, state.current_batch_size, replay.slot_ids.numel(), -1);
        }
        if (!has_tagged_cache) {
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device,
                                          0,
                                          py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.numel(),
                                          0);
        } else {
            for (auto& [tag, dst_inputs] : py_model_inputs_.attention_inputs_by_tag) {
                (void)tag;
                addCudaGraphPrepareFillRegion(fill_params,
                                              dst_inputs.kv_cache_kernel_block_id_device,
                                              0,
                                              dst_inputs.kv_cache_kernel_block_id_device.numel(),
                                              0);
            }
        }
        if (is_target_verify_ && has_padded_rows) {
            // Fixed-width graphs keep positive dummy rows. V41 capacity reuse
            // spends some of those rows on real requests, leaving full/partial/
            // zero ghosts. Both cumulative tails must still end at captured C.
            const int64_t full_end   = state.current_batch_size + dummy_tokens / num_tokens_per_bs_;
            const int32_t partial    = dummy_tokens % num_tokens_per_bs_;
            const int64_t zero_start = full_end + (partial != 0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.prefix_lengths_device,
                                          state.current_batch_size,
                                          selected_graph_batch_size,
                                          0);
            auto fill_lengths = [&](torch::Tensor& tensor) {
                addCudaGraphPrepareFillRegion(
                    fill_params, tensor, state.current_batch_size, full_end, num_tokens_per_bs_);
                addCudaGraphPrepareFillRegion(fill_params, tensor, full_end, zero_start, partial);
                addCudaGraphPrepareFillRegion(fill_params, tensor, zero_start, selected_graph_batch_size, 0);
            };
            fill_lengths(py_model_inputs_.attention_inputs.input_lengths_device);
            fill_lengths(py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device);
            addCudaGraphPrepareIotaRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_seqlens_device,
                                          state.current_batch_size + 1,
                                          full_end + 1,
                                          state.seq_len_sum + num_tokens_per_bs_,
                                          num_tokens_per_bs_);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_seqlens_device,
                                          full_end + 1,
                                          selected_graph_batch_size + 1,
                                          state.seq_len_sum + dummy_tokens);
            addCudaGraphPrepareFillRegionFromDevice(fill_params,
                                                    py_model_inputs_.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size + 1,
                                                    full_end + 1,
                                                    inputs.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size,
                                                    num_tokens_per_bs_,
                                                    num_tokens_per_bs_);
            addCudaGraphPrepareFillRegionFromDevice(fill_params,
                                                    py_model_inputs_.attention_inputs.cu_kv_seqlens_device,
                                                    full_end + 1,
                                                    selected_graph_batch_size + 1,
                                                    inputs.attention_inputs.cu_kv_seqlens_device,
                                                    state.current_batch_size,
                                                    dummy_tokens);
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
            if (py_model_inputs_.attention_inputs.padding_offset.defined()
                && py_model_inputs_.attention_inputs.padding_offset.is_cuda()
                && inputs.attention_inputs.padding_offset.defined()
                && inputs.attention_inputs.padding_offset.is_cuda() && state.current_seq_len > 0) {
                // Exact device equivalent of rebuildPrefillPaddingOffsetTail:
                // dst[live_tokens + i] = (src[live_tokens - 1] - 1) - i.
                addCudaGraphPrepareFillRegionFromDevice(fill_params,
                                                        py_model_inputs_.attention_inputs.padding_offset,
                                                        state.current_seq_len,
                                                        py_model_inputs_.attention_inputs.padding_offset.numel(),
                                                        inputs.attention_inputs.padding_offset,
                                                        state.current_seq_len - 1,
                                                        /*value_offset=*/-1,
                                                        /*step=*/-1);
            }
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
        if (copy_input_data && engram_window_size_ > 0) {
            if (fill_params.region_count < kMaxCudaGraphPrepareFillRegions) {
                addCudaGraphPrepareFillRegion(fill_params,
                                              py_model_inputs_.engram_token_windows,
                                              live_input_tokens * engram_window_size_,
                                              py_model_inputs_.engram_token_windows.numel(),
                                              -1);
            } else {
                py_model_inputs_.engram_token_windows.slice(0, live_input_tokens).fill_(-1);
            }
        }
        if (py_model_inputs_.input_hiddens.defined() && py_model_inputs_.input_hiddens.dim() > 0
            && live_input_tokens < py_model_inputs_.input_hiddens.size(0)) {
            py_model_inputs_.input_hiddens
                .narrow(0, live_input_tokens, py_model_inputs_.input_hiddens.size(0) - live_input_tokens)
                .zero_();
        }
        {
            py::gil_scoped_acquire gil;
            addCudaGraphValidRequestCountFill(attn_pyobj, fill_params, state.current_batch_size);
        }
        if (!uses_device_metadata) {
            invokeCudaGraphPrepareFill(fill_params, cuda_graph::graphGetCurrentStream().stream());
        }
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

    if (!has_tagged_cache && !device_attention_preparation && !skip_host_bt_mirror) {
        // The host mirror must be cleared with the device block table. fillParams
        // walks every graph-batch row and may dereference padding rows when a
        // backend keeps input_lengths uniform for graph-stable cu_seqlens. Without
        // this reset, a padding row can retain a previous replay's block ID and
        // route a KV write into a live request's block. Block 0 is reserved and is
        // therefore the safe destination for padding rows.
        auto& host_bt = py_model_inputs_.attention_inputs.kv_cache_kernel_block_id;
        if (host_bt.defined() && host_bt.numel() > 0 && !host_bt.is_cuda() && host_bt.is_contiguous()) {
            std::memset(host_bt.data_ptr(), 0, static_cast<size_t>(host_bt.numel()) * host_bt.element_size());
        } else {
            host_bt.fill_(0);
        }
    }

    // Graph kernels consume the group-local kernel block tables. Model-owned
    // state caches derive their page views from those same tables. Cache-store
    // operations run outside the graph on the original physical input tables.

    // Explicit async preparation has no token/hidden tensors yet. Synchronous
    // forward instead collects all ready inputs into the same copy plan below.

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
        auto source_tensors      = source.tensors();
        auto destination_tensors = py_model_inputs_.attention_inputs.linear_replay->tensors();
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
        if (py_model_inputs_.attention_inputs.padding_offset.defined()
            && py_model_inputs_.attention_inputs.padding_offset.is_cuda()
            && inputs.attention_inputs.padding_offset.defined() && state.current_seq_len > 0) {
            if (inputs.attention_inputs.padding_offset.is_cuda()) {
                tryAddD2DCopy(inputs.attention_inputs.padding_offset,
                              py_model_inputs_.attention_inputs.padding_offset,
                              state.current_seq_len * sizeof(int));
            } else {
                optimizedCopyAsync(inputs.attention_inputs.padding_offset,
                                   py_model_inputs_.attention_inputs.padding_offset,
                                   state.current_seq_len * sizeof(int));
#if USING_CUDA || USING_ROCM
                if (state.current_seq_len < py_model_inputs_.attention_inputs.padding_offset.numel()) {
                    CudaGraphPrepareFillParams tail_fill;
                    addCudaGraphPrepareFillRegionFromDevice(
                        tail_fill,
                        py_model_inputs_.attention_inputs.padding_offset,
                        state.current_seq_len,
                        py_model_inputs_.attention_inputs.padding_offset.numel(),
                        py_model_inputs_.attention_inputs.padding_offset,
                        state.current_seq_len - 1,
                        /*value_offset=*/-1,
                        /*step=*/-1);
                    invokeCudaGraphPrepareFill(tail_fill, cuda_graph::graphGetCurrentStream().stream());
                }
#endif
            }
        }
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
            if (!device_attention_preparation && !skip_host_bt_mirror && dst_inputs.kv_cache_kernel_block_id.defined()
                && !dst_inputs.kv_cache_kernel_block_id.is_cuda()) {
                auto& host_bt = dst_inputs.kv_cache_kernel_block_id;
                if (host_bt.is_contiguous()) {
                    std::memset(host_bt.data_ptr(), 0, static_cast<size_t>(host_bt.numel()) * host_bt.element_size());
                } else {
                    host_bt.zero_();
                }
            }
            tryAddStridedD2DCopy(src_inputs.kv_cache_kernel_block_id_device,
                                 dst_inputs.kv_cache_kernel_block_id_device);
        }
    }

    if (copy_input_data) {
        prepareInputData(inputs, state, &d2d_copies);
    }

    // Device-only preparation can copy live page IDs and clear padding in one
    // launch. Host metadata backends retain their original ordered preparation.
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(fused_d2d_copy)");
#if USING_CUDA || USING_ROCM
        const bool fused = uses_device_metadata
                           && tryInvokeCudaGraphPrepare(fill_params,
                                                        d2d_copies,
                                                        strided_d2d_copies,
                                                        cuda_graph::graphGetCurrentStream().stream(),
                                                        copy_input_data ? graph_instances_[graph_idx].prepare_replay_ :
                                                                          CudaGraphPrepareReplay{});
#if USING_CUDA
        if (metadata) {
            // Only defer generation when its dependent copies are also in the
            // graph. The ordered fallback needs these source buffers now.
            invokeBuildAttentionInputMetadata(*metadata,
                                              cuda_graph::graphGetCurrentStream().stream(),
                                              fused ? graph_instances_[graph_idx].metadata_replay_ :
                                                      CudaGraphPrepareReplay{});
        }
#else
        (void)metadata;
#endif
        if (!fused) {
            if (uses_device_metadata) {
                invokeCudaGraphPrepareFill(fill_params, cuda_graph::graphGetCurrentStream().stream());
            }
#endif
            fusedCopy(d2d_copies);
            fusedStridedCopy(strided_d2d_copies);
#if USING_CUDA || USING_ROCM
        }
#endif
    }

    // NOTE: we do H2H after D2D copies to let GPU finish the D2D copies as soon as possible,
    // so that the GPU can start the kernel launch as soon as possible.

    if (!device_attention_preparation && !uses_device_metadata) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(host_mirror_copy)");

        // H2H copies (common to both modes)
        //
        // When the incoming metadata is CUDA-resident (the MTP decode path
        // publishes sequence/input lengths on CUDA even in the default host
        // pipeline) while the capture mirrors are host pinned, optimizedCopyAsync
        // becomes an async D2H. callPrepareCudaGraph below consumes those host
        // mirrors synchronously on the CPU (host fill_params / fa2 replan), so the
        // copies must land first. Main's host pipeline used synchronous host
        // memcpy here and never observed stale values.
        auto copyToHostMirror = [skip_host_bt_mirror, &pending_host_mirror_d2h](
                                    const torch::Tensor& src, torch::Tensor& dst, size_t size) {
            if (skip_host_bt_mirror && src.defined() && src.is_cuda() && dst.defined() && !dst.is_cuda()) {
                return;
            }
            optimizedCopyAsync(src, dst, size);
            if (src.defined() && src.numel() > 0 && src.is_cuda() && dst.defined() && !dst.is_cuda()) {
                pending_host_mirror_d2h = true;
            }
        };

        if (!isGenerationPrefillCudaGraph()) {
            const auto& host_cu_seqlens   = inputs.attention_inputs.cu_seqlens;
            const auto& cu_seqlens_source = host_cu_seqlens.defined() && host_cu_seqlens.numel() > 0 ?
                                                host_cu_seqlens :
                                                inputs.attention_inputs.cu_seqlens_device;
            copyToHostMirror(cu_seqlens_source,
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

        if (!has_tagged_cache && !skip_host_bt_mirror) {
            // Common H2H strided copies for kv_cache block tables (both decode & prefill)
            stridedCopyHost(inputs.attention_inputs.kv_cache_kernel_block_id,
                            py_model_inputs_.attention_inputs.kv_cache_kernel_block_id);
        }
        if (!is_prefill_cuda_graph_mode_) {
            copyToHostMirror(inputs.attention_inputs.sequence_lengths,
                             py_model_inputs_.attention_inputs.sequence_lengths,
                             state.current_batch_size * sizeof(int));
            // When the live inputs carry no sequence_lengths at all (target verify
            // feeds the prefill attention path), nothing was copied above, so the
            // whole captured range - not just the padding tail - would otherwise
            // keep the capture-time max_seq_len values.
            const bool has_live_sequence_lengths = inputs.attention_inputs.sequence_lengths.defined()
                                                   && inputs.attention_inputs.sequence_lengths.numel() > 0;
            const bool skip_seq_tail_fill = skip_host_bt_mirror && has_live_sequence_lengths
                                            && inputs.attention_inputs.sequence_lengths.is_cuda();
            const int fill_start = has_live_sequence_lengths ? state.current_batch_size : 0;
            if (!skip_seq_tail_fill && fill_start < selected_graph_batch_size) {
                auto& seq_lens_host = py_model_inputs_.attention_inputs.sequence_lengths;
                if (!seq_lens_host.is_cuda() && seq_lens_host.is_contiguous()
                    && seq_lens_host.scalar_type() == torch::kInt32) {
                    std::fill_n(
                        seq_lens_host.data_ptr<int32_t>() + fill_start, selected_graph_batch_size - fill_start, 0);
                } else {
                    seq_lens_host.slice(0, fill_start, selected_graph_batch_size).fill_(0);
                }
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
                    if (live_input_lengths_on_cuda && pending_host_mirror_d2h) {
                        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(wait_input_lengths_d2h)");
                        host_mirror_copy_event.record(cuda_graph::graphGetCurrentStream());
                        host_mirror_copy_event.synchronize();
                        pending_host_mirror_d2h = false;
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
                } else if (!py_model_inputs_.attention_inputs.padding_offset.is_cuda()) {
                    copyToHostMirror(inputs.attention_inputs.padding_offset,
                                     py_model_inputs_.attention_inputs.padding_offset,
                                     state.current_seq_len * sizeof(int));
                }
            }
        }

        // Multi-group cache: H2H strided copies for group-local block tables.
        if (has_tagged_cache && !skip_host_bt_mirror) {
            for (const auto& [tag, src_inputs] : inputs.attention_inputs_by_tag) {
                auto& dst_inputs = py_model_inputs_.attention_inputs_by_tag.at(tag);
                stridedCopyHost(src_inputs.kv_cache_kernel_block_id, dst_inputs.kv_cache_kernel_block_id);
            }
        }
        if (pending_host_mirror_d2h) {
            host_mirror_copy_event.record(cuda_graph::graphGetCurrentStream());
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

    auto fillCumulativeDummyRows = [dummy_tokens](torch::Tensor& tensor,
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
            values[row] = live_total + std::min<int64_t>((row - live_batch_size) * tokens_per_row, dummy_tokens);
        }
    };

    // Keep the host mirrors consistent with the device-side replay contract.
    // CUDA/HIP device tails were already prepared by the single fused launch above.
    if (!device_attention_preparation && !uses_device_metadata && has_padded_rows && is_target_verify_) {
        py_model_inputs_.attention_inputs.prefix_lengths.slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(0);
        auto* host_lengths = py_model_inputs_.attention_inputs.input_lengths.data_ptr<int32_t>();
        for (int row = state.current_batch_size; row < selected_graph_batch_size; ++row) {
            host_lengths[row] =
                dsparkDummyQueryLength(0, dummy_tokens, row - state.current_batch_size, num_tokens_per_bs_);
        }
        fillCumulativeDummyRows(py_model_inputs_.attention_inputs.cu_seqlens,
                                state.current_batch_size,
                                selected_graph_batch_size,
                                state.seq_len_sum,
                                num_tokens_per_bs_);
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
    } else if (!device_attention_preparation && !uses_device_metadata && has_padded_rows && is_prefill_cuda_graph_mode_
               && !isGenerationPrefillCudaGraph()) {
        py_model_inputs_.attention_inputs.prefix_lengths.slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(0);
        py_model_inputs_.attention_inputs.input_lengths.slice(0, state.current_batch_size, selected_graph_batch_size)
            .fill_(0);
        py_model_inputs_.attention_inputs.cu_seqlens
            .slice(0, state.current_batch_size + 1, selected_graph_batch_size + 1)
            .fill_(state.current_seq_len);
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

    // Non-generation prefill graphs also pad at token granularity: a full live
    // batch can still fill fewer rows than the captured per-request capacity,
    // and the padding_offset mirror copies only the live prefix. Tail rows
    // would keep a previous replay's slot mapping, resolve batch_idx beyond the
    // live batch and touch freed page-table rows, so rebuild them to alias the
    // last live row for every replay.
    if (is_prefill_cuda_graph_mode_ && !isGenerationPrefillCudaGraph()
        && !py_model_inputs_.attention_inputs.padding_offset.is_cuda()) {
        auto& padding_offset_host = py_model_inputs_.attention_inputs.padding_offset;
        RTP_LLM_CHECK_WITH_INFO(rebuildPrefillPaddingOffsetTail(padding_offset_host.data_ptr<int32_t>(),
                                                                static_cast<size_t>(padding_offset_host.numel()),
                                                                state.current_seq_len),
                                "prefill CUDA graph padding tail rebuild failed: capacity=%zu, live_tokens=%d",
                                static_cast<size_t>(padding_offset_host.numel()),
                                state.current_seq_len);
    }

    // Device-only planners are captured ahead of the model. Replay consumes
    // the refreshed graph-owned metadata without re-entering Python here.
    // Host planners still run after their synchronized mirrors are ready.
    // GIL is required: this function may be invoked from an AsyncRunner worker thread
    // (MtpExecutor::decodeStep) and from the engine main thread (PyWrappedModel::forward),
    // neither of which holds the GIL on entry. pybind11's attr() and call operator construct
    // a Python args tuple via PyTuple_New, which segfaults without the GIL.
    if (!graph_instances_[graph_idx].mem_hold_.device_attention_preparation_) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(prepare_cuda_graph)");
        if (pending_host_mirror_d2h) {
            // Wait for the async D2H metadata copies above so the CPU-side
            // fill/plan paths inside prepare_cuda_graph read this step's
            // values instead of the previous step's. The event was recorded
            // at the last mirror copy enqueue, so this never blocks on the
            // fill kernels enqueued after those copies.
            RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(wait_host_mirror_d2h)");
            host_mirror_copy_event.synchronize();
        }
        if (!uses_device_metadata && !isGenerationPrefillCudaGraph() && inputs.attention_inputs.is_prefill
            && inputs.attention_inputs.input_lengths.defined() && inputs.attention_inputs.input_lengths.is_cuda()
            && py_model_inputs_.attention_inputs.prefix_lengths.defined()
            && !py_model_inputs_.attention_inputs.prefix_lengths.is_cuda()
            && py_model_inputs_.attention_inputs.prefix_lengths.numel() >= state.current_batch_size) {
            const auto* prefix_ptr = py_model_inputs_.attention_inputs.prefix_lengths.data_ptr<int32_t>();
            int64_t     prefix_sum = 0;
            for (int i = 0; i < state.current_batch_size; ++i) {
                prefix_sum += prefix_ptr[i];
            }
            const int total_kv = inputs.attention_inputs.total_tokens + static_cast<int>(prefix_sum);
            py_model_inputs_.attention_inputs.context_total_kv_length = total_kv;
            for (auto& [tag, tagged_inputs] : py_model_inputs_.attention_inputs_by_tag) {
                (void)tag;
                tagged_inputs.context_total_kv_length = total_kv;
            }
        }
        py::gil_scoped_acquire gil;
        callPrepareCudaGraph(attn_pyobj, py_model_inputs_, state.current_batch_size);
    }
    prepared_guard.commit();
    completion_guard.committed = true;
}

void CudaGraphRunner::updateKVCacheKernelBlockId(const PyModelInputs& inputs, CudaGraphState& state) {
    c10::InferenceMode inference_guard(true);
    RTP_LLM_PROFILE_SCOPE("cuda_graph.updateKVCacheKernelBlockId");
    const size_t graph_idx =
        is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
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
    return forward(inputs, state, nullptr);
}

PyModelOutputs CudaGraphRunner::forward(const PyModelInputs&                inputs,
                                        CudaGraphState&                     state,
                                        const AttentionInputMetadataParams* metadata) {
    c10::InferenceMode inference_guard(true);
    PyModelOutputs     outputs;

    struct PreparedFlagGuard {
        std::atomic<bool>& flag;
        ~PreparedFlagGuard() {
            flag.store(false, std::memory_order_release);
        }
    } flag_guard{prepared_attention_inputs_};

#if USING_CUDA
    const auto graph_idx = is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
    auto&      instance  = graph_instances_[graph_idx];
    // An async prepare, an alias fallback, or a different input layout must not
    // replay the preceding round's pointers. Every forward starts disabled.
    disableCudaGraphPrepareReplay(instance.prepare_replay_);
    disableCudaGraphPrepareReplay(instance.metadata_replay_);
    if (metadata && (!instance.metadata_replay_.node || prepared_attention_inputs_.load(std::memory_order_acquire))) {
        invokeBuildAttentionInputMetadata(*metadata, cuda_graph::graphGetCurrentStream().stream());
        metadata = nullptr;
    }
#else
    (void)metadata;
#endif
    // decode or embedding model only
    RTP_LLM_LOG_DEBUG("Replay Start");
    if (!prepared_attention_inputs_.load(std::memory_order_acquire)) {
        prepareInputs(inputs, state, metadata);
    } else {
        prepareInputData(inputs, state);
    }
    {
        const size_t graph_idx =
            is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
        checkGraphInputStable(inputs, graph_instances_[graph_idx].mem_hold_.py_model_inputs_);
    }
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
        auto& mem_hold        = graph_instances_[state.current_real_graph_seq_len].mem_hold_;
        outputs.hidden_states = mem_hold.decoder_layer_hidden_states_.slice(0, 0, state.current_seq_len);
        if (mem_hold.mtp_target_hidden_states_.defined()) {
            outputs.mtp_target_hidden_states = mem_hold.mtp_target_hidden_states_.slice(0, 0, state.current_seq_len);
        }
        if (mem_hold.dspark_confidence_hidden_logits_.defined()) {
            outputs.dspark_confidence_hidden_logits =
                mem_hold.dspark_confidence_hidden_logits_.slice(0, 0, state.current_seq_len);
        }
    } else {
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.forward(replayDecode)");
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "cuda_graph.decode_geometry(packed=%d,capture_bs=%d,query_rows=%d,real_rows=%d)",
                is_packed_target_verify_,
                state.current_real_graph_bs,
                state.current_real_graph_bs * num_tokens_per_bs_,
                state.seq_len_sum);
            replayDecode(state.current_real_graph_bs);
        }
        const auto& draft_token_ids = graph_instances_[state.current_real_graph_bs].draft_token_ids_;
        if (draft_token_ids.defined()) {
            outputs.draft_token_ids = draft_token_ids.slice(0, 0, state.current_batch_size);
        }
        outputs.hidden_states =
            graph_instances_[state.current_real_graph_bs].mem_hold_.decoder_layer_hidden_states_.slice(
                0, 0, state.seq_len_sum);
        const auto& mtp_target_hidden_states =
            graph_instances_[state.current_real_graph_bs].mem_hold_.mtp_target_hidden_states_;
        if (mtp_target_hidden_states.defined()) {
            outputs.mtp_target_hidden_states = mtp_target_hidden_states.slice(0, 0, state.seq_len_sum);
        }
        const auto& dspark_confidence_hidden_logits =
            graph_instances_[state.current_real_graph_bs].mem_hold_.dspark_confidence_hidden_logits_;
        if (dspark_confidence_hidden_logits.defined()) {
            outputs.dspark_confidence_hidden_logits = dspark_confidence_hidden_logits.slice(0, 0, state.seq_len_sum);
        }
    }
    // Protect replay storage even if a model bookkeeping callback fails.
    forward_event_.record(cuda_graph::graphGetCurrentStream());
    if (!py_after_replay_method_.is_none()) {
        py::gil_scoped_acquire gil;
        py_after_replay_method_(getCurrentRealGraphSize(state),
                                graph_instances_[getCurrentRealGraphSize(state)].mem_hold_.py_model_inputs_);
    }
    RTP_LLM_LOG_DEBUG("Replay End");
    return outputs;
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
    if (usesFixedCapacityMtpDraftPrefillCudaGraph() || (isMtpDraftPrefillCudaGraph() && uses_glm5_buckets_)) {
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

std::optional<DSparkCapturedCapacity> CudaGraphRunner::capturedDSparkCapacity(int64_t batch) const {
    if (!enable_cuda_graph_ || !is_target_verify_ || !is_packed_target_verify_
        || dspark_capacity_query_width_ <= num_tokens_per_bs_ || num_tokens_per_bs_ <= 0 || batch <= 0
        || batch > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    const auto key = std::lower_bound(capture_range_.begin(), capture_range_.end(), batch);
    if (key == capture_range_.end() || graph_instances_.find(*key) == graph_instances_.end()) {
        return std::nullopt;
    }
    const auto& captured = graph_instances_.at(*key).mem_hold_.py_model_inputs_.input_ids;
    if (!captured.defined() || captured.numel() != static_cast<int64_t>(*key) * num_tokens_per_bs_) {
        return std::nullopt;
    }
    return DSparkCapturedCapacity{*key, captured.numel(), num_tokens_per_bs_ - 1};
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
    state.current_real_graph_bs = *it;
    RTP_LLM_LOG_DEBUG(
        "batch size used in replay: %d (graph key %d)", state.current_batch_size, state.current_real_graph_bs);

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
    const bool observe_fallback = mode == CudaGraphCheckMode::FORWARD;
    const int  graph_key = is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
    const auto graph_it  = graph_instances_.find(graph_key);
    if (graph_it == graph_instances_.end()) {
        if (observe_fallback) {
            RTP_LLM_LOG_WARNING("CUDA graph key %d was not captured, fallback to normal run", graph_key);
        }
        return false;
    }

    if (graph_it->second.requires_uniform_verify_lengths && !inputs.attention_inputs.uniform_verify_lengths) {
        const auto& lengths = inputs.attention_inputs.input_lengths;
        if (lengths.device().is_cuda() || lengths.scalar_type() != torch::kInt32 || !lengths.is_contiguous()) {
            return false;
        }
        const auto* rows = lengths.data_ptr<int32_t>();
        if (!std::all_of(rows, rows + lengths.numel(), [this](auto n) { return n == num_tokens_per_bs_; })) {
            return false;
        }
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
                    "BERT embedding metadata is incompatible with prefill CUDA graph key %d, fallback to normal run",
                    graph_key);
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
                    "combo_position_ids are incompatible with CUDA graph key %d: factor=%d, src_numel=%lld, "
                    "dst_numel=%lld; fallback to normal run (fallback_count=%llu)",
                    graph_key,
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
        // A graph is bound to one layout. The DSpARK wrapper selects the
        // matching budget runner before calling this gate.
        if (inputs.attention_inputs.is_packed_target_verify != is_packed_target_verify_) {
            return false;
        }
        if (!tryGetRealGraphDecodeBatchSize(inputs, state, observe_fallback)) {
            return false;
        }
        const int expected_tokens = state.current_batch_size * num_tokens_per_bs_;
        if (dspark_capacity_query_width_ != 0) {
            const auto geometry = capturedDSparkCapacity(state.current_batch_size);
            const auto plan =
                geometry ?
                    makeDSparkCapacityPlan(*geometry, state.current_batch_size, dspark_capacity_query_width_ - 1) :
                    std::nullopt;
            if (!plan || !isDSparkCapacityShape(*plan, state.seq_len_sum)
                || state.current_real_graph_bs != geometry->graph_batch
                || (inputs.input_hiddens.defined() && inputs.input_hiddens.numel() > 0
                    && inputs.input_hiddens.size(0) != state.seq_len_sum)) {
                return false;
            }
            return canReplaySelectedGraph(inputs, state, mode);
        }
        if (is_packed_target_verify_ && state.seq_len_sum != expected_tokens) {
            // Never reinterpret captured row strides as another budget. The
            // multi-budget wrapper treats a miss as an error for served decode.
            RTP_LLM_LOG_DEBUG("packed target-verify graph width mismatch: captured=%d, batch=%d, tokens=%d; "
                              "graph ineligible",
                              num_tokens_per_bs_,
                              state.current_batch_size,
                              state.seq_len_sum);
            return false;
        }
        RTP_LLM_CHECK_WITH_INFO(state.seq_len_sum == expected_tokens,
                                "target-verify decode graph expects %d tokens (%d batches * %d), got %d",
                                expected_tokens,
                                state.current_batch_size,
                                num_tokens_per_bs_,
                                state.seq_len_sum);
        if (inputs.input_hiddens.defined() && inputs.input_hiddens.numel() > 0
            && inputs.input_hiddens.size(0) != expected_tokens) {
            RTP_LLM_FAIL("target-verify decode graph expects %d input-hidden rows, got %ld",
                         expected_tokens,
                         inputs.input_hiddens.size(0));
        }
        return canReplaySelectedGraph(inputs, state, mode);
    }

    if (inputs.attention_inputs.is_prefill && !is_prefill_cuda_graph_mode_) {
        return false;
    }

    if (is_prefill_cuda_graph_mode_) {
        if (!tryGetRealGraphPrefillSeqLen(inputs, state, observe_fallback)) {
            return false;
        }
        // current_real_graph_seq_len is always *it from lower_bound within capture_range_
        RTP_LLM_LOG_DEBUG("prefill cuda graph replay seq_len key %d", state.current_real_graph_seq_len);
    } else if (!tryGetRealGraphDecodeBatchSize(inputs, state, observe_fallback)) {
        return false;
    }
    if (draft_decode_steps_ > 0 && state.current_batch_size != state.current_real_graph_bs) {
        // The loop captures FP8 head scaling across every captured row.
        // A padded group needs per-step heads over its live rows.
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
    refreshTaggedAttentionInputs(capture_mem_hold_.py_model_inputs_);
}

int CudaGraphRunner::getCurrentRealGraphSize(const CudaGraphState& state) const {
    return is_prefill_cuda_graph_mode_ ? state.current_real_graph_seq_len : state.current_real_graph_bs;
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
    inputs.attention_inputs.is_packed_target_verify = is_packed_target_verify_;

    // input_lengths [batch_size, int32] (decode only)
    inputs.attention_inputs.input_lengths         = torch::full({int(max_bs_)}, num_tokens_per_bs_, options_cpu_int32_);
    inputs.attention_inputs.input_lengths         = inputs.attention_inputs.input_lengths.pin_memory();
    inputs.attention_inputs.input_lengths_device  = inputs.attention_inputs.input_lengths.cuda();
    inputs.attention_inputs.mtp_indexer_seed_rows = torch::zeros({int(max_bs_)}, options_cuda_int32_);
    // sequence_lengths [batch_size, int32] (decode only)
    // sequence_length should in pinned memory
    inputs.attention_inputs.sequence_lengths = torch::ones({int(max_bs_)}, options_cpu_int32_);
    // A captured draft loop advances these lengths between child forwards.
    // Leave room for every step during its initial validation replay.
    inputs.attention_inputs.sequence_lengths.fill_(max_seq_len_ - std::max(num_tokens_per_bs, draft_decode_steps_) - 1);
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
#if USING_CUDA
    } else if (usesFixedCapacityMtpDraftPrefillCudaGraph()) {
        // Keep fixed-capacity MTP draft prefill padding_offset on CUDA so replay
        // refreshes live rows via fused D2D copy and rebuilds padding tails on GPU
        // without host-mirror D2H or host synchronization.
        inputs.attention_inputs.padding_offset = torch::zeros({padding_offset_capacity}, options_cuda_int32_);
#endif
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
    } else if (is_target_verify_ || (num_tokens_per_bs_ > 1 && num_tokens_per_bs_ != max_seq_len_)) {
        // Budget zero still verifies one anchor per request. It is a target
        // graph with width one, not a max_seq_len prefill graph.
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
        // Generation prefill sizes each optional ID buffer by total tokens.
        if (position_encoding_.defined() && position_encoding_.numel() > 0) {
            inputs.bert_embedding_inputs.combo_position_ids = torch::zeros({max_num_token}, options_cuda_int32);
            inputs.bert_embedding_inputs.position_encoding  = position_encoding_;
        }
        if (token_type_embedding_.defined() && token_type_embedding_.numel() > 0) {
            inputs.bert_embedding_inputs.combo_tokens_type_ids = torch::zeros({max_num_token}, options_cuda_int32);
            inputs.bert_embedding_inputs.token_type_embedding  = token_type_embedding_;
        }
    } else if (isEmbeddingStylePrefillCudaGraph() || position_encoding_.defined() || token_type_embedding_.defined()) {
        // Legacy embedding graphs expose both ID buffers even without BERT weights.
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
        if (is_target_verify_) {
            RTP_LLM_LOG_INFO("Target verification graph: packed=%d, tokens_per_bs=%d, max_bs=%zu, max_query_rows=%d",
                             is_packed_target_verify_,
                             num_tokens_per_bs_,
                             max_bs_,
                             max_num_token_);
        }

        PyModelInputs inputs;
        inputs.expert_token_counts = capture_mem_hold_.py_model_inputs_.expert_token_counts;
        // Allocate top-level model inputs here. initCaptureAttentionInputs()
        // owns only attention metadata and must not replace this tensor because
        // the captured graph retains its address.
        inputs.input_ids = torch::zeros({max_num_token_}, options_cuda_int32_);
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
        if (initial_outputs.dspark_confidence_hidden_logits.defined()) {
            RTP_LLM_CHECK_WITH_INFO(initial_outputs.dspark_confidence_hidden_logits.is_cuda()
                                        && initial_outputs.dspark_confidence_hidden_logits.scalar_type()
                                               == torch::kFloat32
                                        && initial_outputs.dspark_confidence_hidden_logits.dim() == 2
                                        && initial_outputs.dspark_confidence_hidden_logits.size(1) == 1,
                                    "V4.1 confidence hidden logits must be CUDA FP32 [tokens, 1]");
            RTP_LLM_CHECK_WITH_INFO(initial_outputs.dspark_confidence_hidden_logits.size(0) == max_num_token_,
                                    "V4.1 confidence hidden-logit rows mismatch graph capacity: %ld != %d",
                                    initial_outputs.dspark_confidence_hidden_logits.size(0),
                                    max_num_token_);
            capture_mem_hold_.setDsparkConfidenceHiddenLogits(
                torch::zeros_like(initial_outputs.dspark_confidence_hidden_logits));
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
        logCudaGraphPoolMemory("after_capture");
    } else {
        initKernelInternalMemory();
        RTP_LLM_LOG_INFO("CUDA graph capture is not enabled, skipping initialization");
    }
}

void CudaGraphRunner::replayGraph(int key) {
    auto& instance = graph_instances_.at(key);
    auto& graph    = instance.draft_loop_graph_ ? *instance.draft_loop_graph_ : instance.graph_;
    try {
        retryOnceOnTorchCudaOom(
            [&]() { graph.replay(); },
            [&](const std::exception& exception) {
                RTP_LLM_LOG_WARNING("[GPU Graph Replay] OOM, empty torch cache and retry once: key=%d mode=%s "
                                    "target_verify=%d error=%s",
                                    key,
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
                                "not retrying: key=%d mode=%s target_verify=%d error=%s",
                                key,
                                is_prefill_cuda_graph_mode_ ? "prefill" : "decode",
                                is_target_verify_,
                                exception.what());
        }
#endif
        throw;
    }
}

void CudaGraphRunner::captureOneGraphInstance(int key, const char* key_type) {
    auto inputs = graph_instances_[key].mem_hold_.py_model_inputs_;
    const auto prepare_device_attention = [&]() {
        if (graph_instances_[key].mem_hold_.device_attention_preparation_) {
            // Use graph-owned storage, never a tensor from an individual
            // request. The backend refresh runs on each replay after
            // prepareAttentionInputs has copied the live device metadata.
            const auto seq_lens = (is_prefill_cuda_graph_mode_ || is_target_verify_) ?
                                      torch::Tensor() :
                                      (inputs.attention_inputs.sequence_lengths_plus_1_device - 1);
            auto view = deviceAttentionPrepareView(inputs, seq_lens);
            callPrepareCudaGraph(graph_instances_[key].mem_hold_.attn_pyobj_,
                                 view,
                                 static_cast<int>(inputs.attention_inputs.input_lengths.numel()));
        }
    };

    // Generation/embedding prefill have framework CPU metadata consumers even
    // if a Python backend itself is device-only. Decode and MTP draft-prefill
    // can omit host mirror refresh only after the captured backend explicitly
    // promises that neither prepare nor replay reads host metadata values.
    // Device fills, D2D copies and replay event dependencies remain unchanged.
    graph_instances_[key].mem_hold_.uses_device_metadata_ =
        !isGenerationPrefillCudaGraph() && !isEmbeddingStylePrefillCudaGraph()
        && cudaGraphBackendFlag(graph_instances_[key].mem_hold_.attn_pyobj_, "cuda_graph_uses_device_metadata");

    size_t pre_capture_reserved = cuda_graph::graphReservedBytes();

    // Attention preparation and input initialization run on the caller's
    // stream. Order the capture stream after them before warming stream-local
    // backends (for example MegaMHC) on the stream that will actually capture.
    // This dependency is initialization-only; graph replay is unchanged.
    auto inputs_ready = cuda_graph::makeGraphEvent();
    inputs_ready.record(cuda_graph::graphGetCurrentStream());
    inputs_ready.block(capture_stream_);
    CudaGraphStreamLife stream_life(capture_stream_);

    // WarmUp twice (params already prepared in attn impl __init__/create_params when instance was created)
    RTP_LLM_LOG_INFO("WarmUp for %s %d start.", key_type, key);
    auto attn_pyobj = graph_instances_[key].mem_hold_.attn_pyobj_;
    try {
        // Run the same backend that will be captured for this exact key.  In
        // particular, static torch.compile/Triton specializations must be
        // materialized before graphCaptureBegin rather than during capture.
        ScopedEnvFlag                    cuda_graph_warmup("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", "1");
        ScopedCudaGraphWarmupForwardFlag forward_phase;
        prepare_device_attention();
        py_forward_method_(inputs, attn_pyobj);
        if (!py_after_warmup_method_.is_none()) {
            py_after_warmup_method_(inputs);
        }
        prepare_device_attention();
        py_forward_method_(inputs, attn_pyobj);
        if (!py_after_warmup_method_.is_none()) {
            py_after_warmup_method_(inputs);
        }
    } catch (...) {
        RTP_LLM_LOG_ERROR("WarmUp forward failed for %s %d; draining submitted GPU work before rethrow", key_type, key);
        // A backend can submit work and then throw. Inputs and attention
        // metadata belong to the caller stream, so restoring that stream and
        // destroying the runner before these reads finish would allow unsafe
        // allocator reuse. Keep the original exception even if draining fails.
        try {
            cuda_graph::graphDeviceSynchronize();
        } catch (const std::exception& e) {
            capture_session_may_be_dirty_.store(true, std::memory_order_release);
            RTP_LLM_LOG_ERROR("WarmUp failure drain failed for %s %d; retaining runner: %s", key_type, key, e.what());
        } catch (...) {
            capture_session_may_be_dirty_.store(true, std::memory_order_release);
            RTP_LLM_LOG_ERROR(
                "WarmUp failure drain failed for %s %d; retaining runner: unknown exception", key_type, key);
        }
        throw;
    }
    RTP_LLM_LOG_INFO("WarmUp for %s %d successfully.", key_type, key);

    {
        // sync before capture
        try {
            cuda_graph::graphDeviceSynchronize();
        } catch (...) {
            // A failed drain cannot establish that cross-stream warmup reads
            // have finished, even when both Python forwards returned normally.
            capture_session_may_be_dirty_.store(true, std::memory_order_release);
            throw;
        }

        auto&       graph               = graph_instances_[key].graph_;
        std::string output_dot_filename = "";
        if (enable_cuda_graph_debug_mode_) {
            graph.enable_debug_mode();
            std::string key_type_str = std::string(key_type);
            std::replace(key_type_str.begin(), key_type_str.end(), ' ', '_');
            output_dot_filename = "cuda_graph_tokens" + std::to_string(num_tokens_per_bs_) + "_" + key_type_str + "_"
                                  + std::to_string(key) + "_visualization.dot";
            RTP_LLM_LOG_INFO("CUDA Graph debug mode enabled, output file: %s", output_dot_filename.c_str());
        }
        RTP_LLM_LOG_INFO("Capture for %s %d begin.", key_type, key);
        PyModelOutputs outputs;
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
        EngramVerifyGraphNodes engram_nodes;
#endif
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
                prepare_device_attention();
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
                constexpr const char* fork_attr  = "_cuda_graph_engram_forked";
                const bool            offer_fork = is_target_verify_ && engram_window_size_ > 0
                                        && graph_instances_[key].mem_hold_.uses_device_metadata_
                                        && py::hasattr(attn_pyobj, fork_attr);
                // The backend opts in at the exact point where only Engram
                // work has been captured. An ineligible L1 keeps the existing
                // serial input preparation even on the same backend.
                std::shared_ptr<EngramVerifyGraphNodes> fork_nodes;
                if (offer_fork) {
                    fork_nodes                 = std::make_shared<EngramVerifyGraphNodes>();
                    attn_pyobj.attr(fork_attr) = py::cpp_function(
                        [weak = std::weak_ptr<EngramVerifyGraphNodes>(fork_nodes), stream = capture_stream_.stream()] {
                            const auto nodes = weak.lock();
                            RTP_LLM_CHECK_WITH_INFO(nodes && !nodes->windows
                                                        && stream == cuda_graph::graphGetCurrentStream().stream(),
                                                    "Engram verify fork must run once on the main capture stream");
                            *nodes = captureEngramVerifyFork(stream);
                        });
                }
                auto clear_fork = c10::make_scope_exit([&] {
                    if (offer_fork) {
                        attn_pyobj.attr(fork_attr) = py::none();
                    }
                });
#endif
                auto py_outputs_obj = py_forward_method_(inputs, attn_pyobj);
                outputs             = py_outputs_obj.cast<PyModelOutputs>();
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
                if (fork_nodes) {
                    engram_nodes = *fork_nodes;
                }
#endif
            } catch (const py::error_already_set& e) {
                RTP_LLM_LOG_ERROR("Capture forward failed for %s %d: %s", key_type, key, e.what());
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
            auto& dspark_confidence_hidden_logits = graph_instances_[key].mem_hold_.dspark_confidence_hidden_logits_;
            RTP_LLM_CHECK_WITH_INFO(dspark_confidence_hidden_logits.defined()
                                        == outputs.dspark_confidence_hidden_logits.defined(),
                                    "V4.1 confidence hidden-logit output presence changed during CUDA graph capture");
            if (dspark_confidence_hidden_logits.defined()) {
                RTP_LLM_CHECK_WITH_INFO(
                    dspark_confidence_hidden_logits.sizes() == outputs.dspark_confidence_hidden_logits.sizes()
                        && outputs.dspark_confidence_hidden_logits.scalar_type() == torch::kFloat32
                        && outputs.dspark_confidence_hidden_logits.device() == dspark_confidence_hidden_logits.device(),
                    "V4.1 confidence hidden-logit shape, dtype or device changed during CUDA graph capture");
                dspark_confidence_hidden_logits.copy_(outputs.dspark_confidence_hidden_logits);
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
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
        auto& instance = graph_instances_[key];
        if (engram_nodes.windows) {
            const auto& windows                    = instance.mem_hold_.py_model_inputs_.engram_token_windows;
            instance.prepare_replay_.node          = engram_nodes.prepare;
            instance.prepare_replay_.windows_node  = engram_nodes.windows;
            instance.prepare_replay_.windows_dst   = windows.data_ptr();
            instance.prepare_replay_.windows_bytes = windows.nbytes();
            instance.metadata_replay_.node         = engram_nodes.metadata;
        } else if (instance.mem_hold_.uses_device_metadata_
                   && cudaGraphBackendFlag(attn_pyobj, "cuda_graph_preparation_in_graph")) {
            instance.prepare_replay_.node = addCudaGraphPrepareNode(graph.raw_cuda_graph());
            instance.metadata_replay_.node =
                addAttentionInputMetadataNode(graph.raw_cuda_graph(), instance.prepare_replay_.node);
        }
        if (instance.prepare_replay_.node) {
            // Keep PyTorch's replay path (including generator bookkeeping).
            graph.instantiate();
            instance.prepare_replay_.exec = instance.metadata_replay_.exec = graph.raw_cuda_graph_exec();
            disableCudaGraphPrepareReplay(instance.prepare_replay_);
            disableCudaGraphPrepareReplay(instance.metadata_replay_);
        }
#endif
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
        RTP_LLM_LOG_INFO("[CudaGraph Memory] captured %s %d: pool_delta=%zu MiB, total_reserved=%zu MiB",
                         key_type,
                         key,
                         graph_pool_delta / 1024 / 1024,
                         post_capture_reserved / 1024 / 1024);
    }
}

void CudaGraphRunner::replayAndSyncCheck(int key, const char* key_type) {
    RTP_LLM_LOG_INFO("replay start check for %s %d", key_type, key);
    replayGraph(key);
    cuda_graph::graphDeviceSynchronize();
    RTP_LLM_LOG_INFO("replay end check for %s %d", key_type, key);
}

void CudaGraphRunner::checkGraphInputStable(const PyModelInputs& inputs, const PyModelInputs& captured_inputs) const {
    // prepareInputData() does not copy this externally owned buffer. Replay
    // writes directly into the allocation captured for the selected graph.
    const auto& captured = captured_inputs.expert_token_counts;
    const auto& replay   = inputs.expert_token_counts;
    if (!captured.defined() && !replay.defined()) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(captured.defined() == replay.defined(),
                            "expert token counts presence changed after CUDA graph capture");
    RTP_LLM_CHECK_WITH_INFO(captured.data_ptr() == replay.data_ptr(),
                            "expert token counts buffer changed after CUDA graph capture: capture=%p replay=%p",
                            static_cast<const void*>(captured.data_ptr()),
                            static_cast<const void*>(replay.data_ptr()));
    RTP_LLM_CHECK_WITH_INFO(captured.sizes() == replay.sizes() && captured.scalar_type() == replay.scalar_type()
                                && captured.device() == replay.device()
                                && captured.is_contiguous() == replay.is_contiguous(),
                            "expert token counts metadata changed after CUDA graph capture");
}

void CudaGraphRunner::prepareCaptureInputs(PyModelInputs& inputs, int batch_size, int seq_len_or_tokens) {
    inputs.expert_token_counts = capture_mem_hold_.py_model_inputs_.expert_token_counts;
    // Common slice operations for input_ids and padding_offset
    inputs.attention_inputs.is_prefill       = is_prefill_cuda_graph_mode_ || is_target_verify_;
    inputs.attention_inputs.is_target_verify = is_target_verify_;
    inputs.attention_inputs.is_draft_extend  = role_ == CudaGraphRole::MTP_DRAFT_PREFILL;
    inputs.attention_inputs.is_cuda_graph    = true;
    // Request-lane MTP draft prefill has fixed lanes per captured request,
    // while each graph key captures only its own request capacity.
    const int token_slice_len = seq_len_or_tokens;
    inputs.input_ids          = capture_mem_hold_.py_model_inputs_.input_ids.slice(0, 0, token_slice_len);
    inputs.attention_inputs.is_packed_target_verify = is_packed_target_verify_;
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

    // Common slice operations for attention inputs
    if (capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.defined()) {
        if (capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.size(0) > 0) {
            inputs.attention_inputs.prefix_lengths =
                capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.slice(0, 0, batch_size);
            inputs.attention_inputs.prefix_lengths_device =
                capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths_device.slice(0, 0, batch_size);
        } else {
            // For decode CUDA graph mode: prefix_lengths is empty tensor
            inputs.attention_inputs.prefix_lengths = capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths;
        }
    }
    inputs.attention_inputs.sequence_lengths =
        capture_mem_hold_.py_model_inputs_.attention_inputs.sequence_lengths.slice(0, 0, batch_size);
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
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.slice(0, 0, batch_size);
    inputs.attention_inputs.kv_cache_kernel_block_id =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id.slice(0, 0, batch_size);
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
    inputs.attention_inputs.cu_kv_seqlens_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens_device.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.decode_cu_seqlens_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.decode_cu_seqlens_device.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.decode_cu_seqlens =
        capture_mem_hold_.py_model_inputs_.attention_inputs.decode_cu_seqlens.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.sequence_lengths_plus_1_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device.slice(0, 0, batch_size);

    inputs.attention_inputs_by_tag.clear();
    for (const auto& [tag, cap_attn] : capture_mem_hold_.py_model_inputs_.attention_inputs_by_tag) {
        auto tagged_inputs = inputs.attention_inputs;
        tagged_inputs.kv_cache_kernel_block_id_device =
            cap_attn.kv_cache_kernel_block_id_device.slice(0, 0, batch_size);
        tagged_inputs.kv_cache_kernel_block_id = cap_attn.kv_cache_kernel_block_id.slice(0, 0, batch_size);
        tagged_inputs.kv_cache_block_id_device = cap_attn.kv_cache_block_id_device.defined() ?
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
    CaptureMemoryHold hold(capture_mem_hold_.decoder_layer_hidden_states_.slice(0, 0, tokens_count),
                           inputs,
                           is_prefill_cuda_graph_mode_ || is_target_verify_ || num_tokens_per_bs_ > 1);
    if (capture_mem_hold_.mtp_target_hidden_states_.defined()) {
        hold.setMtpTargetHiddenStates(capture_mem_hold_.mtp_target_hidden_states_.slice(0, 0, tokens_count));
    }
    if (capture_mem_hold_.dspark_confidence_hidden_logits_.defined()) {
        hold.setDsparkConfidenceHiddenLogits(
            capture_mem_hold_.dspark_confidence_hidden_logits_.slice(0, 0, tokens_count));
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
