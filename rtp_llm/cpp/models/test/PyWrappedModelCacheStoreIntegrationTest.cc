#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <ATen/record_function.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/library.h>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "kmonitor/client/MetricType.h"
#include "kmonitor/client/core/MetricsRecord.h"
#include "rtp_llm/cpp/engine_base/WeightsConverter.h"
#include "rtp_llm/cpp/models/models_weight/W.h"
#include "rtp_llm/cpp/disaggregate/cache_store/CacheStore.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/models/HiddenStateCapturePublisher.h"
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
    static GptModelInputs padInputs(PyWrappedModel& model, const GptModelInputs& inputs) {
        return model.sp_padder_.padInputs(inputs, model.buffer_holder_);
    }

    static void replaceContextParallelProcessor(PyWrappedModel&                            model,
                                                std::unique_ptr<IContextParallelProcessor> processor) {
        model.context_parallel_processor_ = std::move(processor);
    }

    static GptModelOutputs
    forwardPostLayersLastHidden(PyWrappedModel& model, const torch::Tensor& hidden, const GptModelInputs& inputs) {
        return model.forwardPostLayersLastHidden(hidden, inputs);
    }

    static void setProposalLogitsBuffer(PyWrappedModel& model, const torch::Tensor& buffer) {
        model.proposal_logits_buffer_ = buffer;
    }

    static GptModelOutputs nativePostLayers(PyWrappedModel&      model,
                                            const torch::Tensor& hidden,
                                            const torch::Tensor& indexes,
                                            bool                 compact,
                                            bool                 need_all_logits) {
        GptModelInputs inputs;
        inputs.lm_output_indexes = indexes;
        if (compact) {
            return model.forwardPostLayersLastHidden(hidden, inputs);
        }
        return model.forwardPostLayers(
            hidden, true, need_all_logits, indexes, hidden.size(0), inputs, torch::Tensor(), true);
    }

    static torch_ext::PyAttentionInputs buildAttentionInputs(PyWrappedModel& model, const GptModelInputs& inputs) {
        model.d2d_copies_.clear();
        auto result = model.buildPyAttentionInputs(inputs);
        fusedCopy(model.d2d_copies_);
        return result;
    }

    static torch_ext::PyAttentionInputs
    buildCacheStoreInputs(PyWrappedModel& model, const GptModelInputs& inputs, const GptModelInputs& host_inputs) {
        model.prepareAttentionInputs(inputs, true, &host_inputs);
        return model.attention_inputs_;
    }

    static bool generationPrefillCudaGraphReady(const PyWrappedModel& model) {
        return model.generation_prefill_graph_runner_ != nullptr;
    }

    static kmonitor::MetricsReporterPtr captureMetricsReporter(HiddenStateCapturePublisher& publisher) {
        return publisher.metrics_reporter_;
    }

    static HiddenStateCapturePublisher* capturePublisher(PyWrappedModel& model) {
        return model.hidden_state_capture_publisher_.get();
    }

    static py::object captureStore(PyWrappedModel& model) {
        auto* publisher = capturePublisher(model);
        return publisher ? publisher->store_ : py::none();
    }

    static bool attentionInputsPrepared(const PyWrappedModel& model) {
        return model.prepared_attention_inputs_.load(std::memory_order_acquire);
    }

    static py::dict preparedAttentionMetadata(const PyWrappedModel& model) {
        py::dict result;
        result["input_lengths"] = model.attention_inputs_.input_lengths.cpu().clone();
        result["position_ids"] = model.attention_inputs_.combo_position_ids.cpu().clone();
        result["kernel_block_ids"] = model.attention_inputs_.kv_cache_kernel_block_id_device.cpu().clone();
        return result;
    }

    // Idle is not proof of successful publication or safe quota release.
    static bool waitCaptureDrain(HiddenStateCapturePublisher& publisher, std::chrono::milliseconds timeout) {
        std::optional<py::gil_scoped_release> release;
        if (Py_IsInitialized() && PyGILState_Check()) {
            release.emplace();
        }
        std::unique_lock<std::mutex> lock(publisher.state_mutex_);
        const auto                  idle = [&] {
            return publisher.pending_.empty() && !publisher.worker_active_ && !publisher.cleanup_requested_;
        };
        const bool                   ready =
            publisher.state_changed_.wait_for(lock, timeout, [&] { return publisher.worker_finished_ || idle(); });
        return ready && idle();
    }

    static bool pollCapture(HiddenStateCapturePublisher& publisher) {
        {
            std::lock_guard<std::mutex> lock(publisher.state_mutex_);
            publisher.cleanup_requested_ = true;
        }
        publisher.state_changed_.notify_all();
        return waitCaptureDrain(publisher, std::chrono::seconds(10));
    }

    static uint64_t reservationGeneration(HiddenStateCapturePublisher& publisher, int64_t request_id) {
        std::lock_guard<std::mutex> lock(publisher.state_mutex_);
        return publisher.reservations_.at(request_id).generation;
    }

    static bool pollWithKeyCopyFailure(HiddenStateCapturePublisher& publisher) {
        return publisher.pollSourceKeys([] { throw std::bad_alloc(); });
    }

    static void drainCapture(PyWrappedModel& model) {
        if (auto* publisher = capturePublisher(model)) {
            if (!waitCaptureDrain(*publisher, std::chrono::seconds(10))) {
                throw std::runtime_error("capture worker did not drain within 10 seconds");
            }
        }
    }

    static bool waitCaptureStopping(HiddenStateCapturePublisher& publisher, std::chrono::milliseconds timeout) {
        std::optional<py::gil_scoped_release> release;
        if (Py_IsInitialized() && PyGILState_Check()) {
            release.emplace();
        }
        std::unique_lock<std::mutex> lock(publisher.state_mutex_);
        return publisher.state_changed_.wait_for(lock, timeout, [&] { return publisher.stopping_; });
    }

    static HiddenStateCaptureStats captureStats(PyWrappedModel& model) {
        auto* publisher = capturePublisher(model);
        return publisher ? publisher->stats() : HiddenStateCaptureStats{};
    }

    static HiddenStateCaptureFatalState captureFatalState(PyWrappedModel& model) {
        auto* publisher = capturePublisher(model);
        return publisher ? publisher->fatalState() : HiddenStateCaptureFatalState{};
    }

    static std::string captureDiagnostic(PyWrappedModel& model) {
        auto* publisher = capturePublisher(model);
        return publisher ? publisher->diagnostic() : model.hidden_state_capture_initialization_error_;
    }

    static void closeCapture(PyWrappedModel& model) {
        if (auto* publisher = capturePublisher(model)) {
            publisher->flushAndClose();
        }
    }

    static py::dict preparedTagMetadata(const PyWrappedModel& model, bool include_common = false) {
        py::dict result;
        auto     inputs_by_tag = model.attention_inputs_by_tag_;
        if (include_common)
            inputs_by_tag.emplace("common", model.attention_inputs_);
        for (const auto& [tag, inputs] : inputs_by_tag) {
            py::dict metadata;
            metadata["sequence_lengths_plus_1"] = inputs.sequence_lengths_plus_1_device.clone();
            metadata["decode_cu_seqlens"]       = inputs.decode_cu_seqlens_device.clone();
            metadata["valid_token_mask"] =
                inputs.valid_token_mask.defined() ? py::cast(inputs.valid_token_mask.clone()) : py::none();
            metadata["valid_token_count"] = inputs.valid_token_count;
            result[py::str(tag)]          = std::move(metadata);
        }
        return result;
    }
};

namespace {

// Native gate inside the actual CPU-ID ATen transfer. Unlike a Python Event
// wait, this callback does not release the GIL on the worker's behalf.
struct CaptureAtenProbeState {
    std::mutex              mutex;
    std::condition_variable changed;
    const std::thread::id   producer = std::this_thread::get_id();
    bool                    entered{false};
    bool                    resumed{false};
    bool                    held_gil{true};
    bool                    timed_out{false};
};

std::shared_ptr<CaptureAtenProbeState> capture_aten_probe;

std::unique_ptr<at::ObserverContext> observeCaptureAten(const at::RecordFunction& fn) {
    auto state = std::atomic_load(&capture_aten_probe);
    if (!state || state->producer == std::this_thread::get_id()
        || (std::strcmp(fn.name(), "aten::to") != 0 && std::strcmp(fn.name(), "aten::_to_copy") != 0)) {
        return nullptr;
    }
    const auto inputs = fn.inputs();
    if (inputs.empty() || !inputs[0].isTensor()) {
        return nullptr;
    }
    const auto tensor = inputs[0].toTensor();
    if (!tensor.device().is_cpu() || tensor.scalar_type() != torch::kInt32 || tensor.dim() != 1
        || tensor.numel() != 5) {
        return nullptr;
    }
    std::unique_lock<std::mutex> lock(state->mutex);
    if (state->entered) {
        return nullptr;
    }
    state->entered  = true;
    state->held_gil = PyGILState_Check();
    state->changed.notify_all();
    state->timed_out = !state->changed.wait_for(lock, std::chrono::seconds(10), [&] { return state->resumed; });
    return nullptr;
}

class CaptureAtenProbe {
public:
    CaptureAtenProbe(): state_(std::make_shared<CaptureAtenProbeState>()) {
        // Tests install before creating the publisher and remove after its join,
        // as required by RecordFunction's global callback lifecycle.
        if (std::atomic_load(&capture_aten_probe)) {
            throw std::runtime_error("capture ATen probe already installed");
        }
        std::atomic_store(&capture_aten_probe, state_);
        try {
            handle_ = at::addGlobalCallback(at::RecordFunctionCallback(&observeCaptureAten).needsInputs(true));
        } catch (...) {
            std::atomic_store(&capture_aten_probe, std::shared_ptr<CaptureAtenProbeState>());
            throw;
        }
    }
    ~CaptureAtenProbe() {
        close();
    }

    py::dict wait(int64_t timeout_ms) {
        if (timeout_ms < 0) {
            throw std::invalid_argument("capture probe timeout must be nonnegative");
        }
        bool entered, held_gil, timed_out;
        {
            py::gil_scoped_release       release;
            std::unique_lock<std::mutex> lock(state_->mutex);
            entered   = state_->changed.wait_for(
                lock, std::chrono::milliseconds(timeout_ms), [&] { return state_->entered; });
            held_gil  = state_->held_gil;
            timed_out = state_->timed_out;
        }
        py::dict result;
        result["entered"]   = entered;
        result["held_gil"]  = held_gil;
        result["timed_out"] = timed_out;
        return result;
    }
    void resume() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->resumed = true;
        state_->changed.notify_all();
    }
    void close() {
        resume();
        if (handle_) {
            at::removeCallback(*handle_);
            handle_.reset();
            std::atomic_store(&capture_aten_probe, std::shared_ptr<CaptureAtenProbeState>());
        }
    }

private:
    std::shared_ptr<CaptureAtenProbeState> state_;
    std::optional<at::CallbackHandle>      handle_;
};

constexpr int    kLayerId        = 0;
constexpr size_t kPhysicalBlocks = 8;

void ensureRuntimeInitialized();

struct MetricSnapshot {
    std::string          name;
    double               value;
    kmonitor::MetricType type;
};

std::optional<MetricSnapshot> readMetric(kmonitor::MutableMetric* mutable_metric, const kmonitor::MetricsTags& tags) {
    auto* metric = mutable_metric->DeclareMetric(&tags);
    if (metric == nullptr) {
        throw std::runtime_error("failed to declare hidden-state capture metric");
    }
    kmonitor::MetricsRecord record(nullptr, nullptr, 0);
    metric->Snapshot(&record, /*period=*/1000);
    mutable_metric->UndeclareMetric(metric);
    if (record.Values().empty()) {
        return std::nullopt;
    }
    if (record.Values().size() != 1) {
        throw std::runtime_error("expected one hidden-state capture metric snapshot value");
    }
    return MetricSnapshot{
        record.Values().front()->Name(), std::stod(record.Values().front()->Value()), mutable_metric->GetMetricType()};
}

class FakeMetricsReporter {
public:
    FakeMetricsReporter(): reporter_(std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{})) {}
    explicit FakeMetricsReporter(kmonitor::MetricsReporterPtr reporter): reporter_(std::move(reporter)) {}

    const kmonitor::MetricsReporterPtr& reporter() const {
        return reporter_;
    }

    py::tuple snapshotHiddenStateCaptureMetrics() const {
        auto*    metrics = reporter_->getMetricsGroup<RtpLLMHiddenStateCaptureMetrics>();
        py::dict values;
        py::dict types;
        addMetric(values, types, metrics->admission_rejected_qps_metric);
        addMetric(values, types, metrics->eligibility_skip_qps_metric);
        addMetric(values, types, metrics->batch_cancelled_requests_metric);
        addMetric(values, types, metrics->skip_capacity_qps_metric);
        addMetric(values, types, metrics->skip_config_qps_metric);
        addMetric(values, types, metrics->skip_unavailable_qps_metric);
        addMetric(values, types, metrics->quota_samples_metric);
        addMetric(values, types, metrics->quota_bytes_metric);
        addMetric(values, types, metrics->quota_tokens_metric);
        addMetric(values, types, metrics->pending_put_dropped_samples_qps_metric);
        addMetric(values, types, metrics->batch_qps_metric);
        addMetric(values, types, metrics->publish_success_qps_metric);
        addMetric(values, types, metrics->failure_qps_metric);
        addMetric(values, types, metrics->initialization_failure_qps_metric);
        addMetric(values, types, metrics->layout_failure_qps_metric);
        addMetric(values, types, metrics->prepare_failure_qps_metric);
        addMetric(values, types, metrics->quantize_failure_qps_metric);
        addMetric(values, types, metrics->store_failure_qps_metric);
        addMetric(values, types, metrics->shutdown_failure_qps_metric);
        addMetric(values, types, metrics->hard_contract_failure_qps_metric);
        addMetric(values, types, metrics->request_error_failure_qps_metric);
        addMetric(values, types, metrics->operational_failure_qps_metric);
        addMetric(values, types, metrics->duplicate_request_id_qps_metric);
        addMetric(values, types, metrics->broken_rejection_qps_metric);
        addMetric(values, types, metrics->bf16_publish_qps_metric);
        addMetric(values, types, metrics->fp8_publish_qps_metric);
        addMetric(values, types, metrics->publish_latency_us_metric);
        addMetric(values, types, metrics->quantize_latency_us_metric);
        addMetric(values, types, metrics->store_put_latency_us_metric);
        addMetric(values, types, metrics->publish_request_count_metric);
        addMetric(values, types, metrics->publish_token_count_metric);
        addMetric(values, types, metrics->publish_payload_bytes_metric);
        addMetric(values, types, metrics->publish_input_ids_bytes_metric);
        addMetric(values, types, metrics->publish_aux_hidden_bytes_metric);
        addMetric(values, types, metrics->publish_last_hidden_bytes_metric);
        addMetric(values, types, metrics->publish_scale_bytes_metric);
        addMetric(values, types, metrics->capture_enabled_metric);
        addMetric(values, types, metrics->capture_broken_metric);
        return py::make_tuple(std::move(values), std::move(types));
    }

private:
    void addMetric(py::dict& values, py::dict& types, kmonitor::MutableMetric* metric) const {
        if (auto snapshot = readMetric(metric, kmonTagsWithServiceStatus(&reporter_->getTags()));
            snapshot.has_value()) {
            const auto name        = py::str(snapshot->name);
            values[name]           = snapshot->value;
            types[std::move(name)] = static_cast<unsigned int>(snapshot->type);
        }
    }

private:
    kmonitor::MetricsReporterPtr reporter_;
};
void ensureRuntimeInitialized() {
    static std::once_flag runtime_once;
    std::call_once(runtime_once, []() {
        if (!isRuntimeInitialized()) {
            initRuntime(0);
        }
    });
}

py::dict runTpSyncCacheRows(int                             rank,
                            const std::vector<std::string>& tags,
                            torch::Tensor                   blocks,
                            torch::Tensor                   kernel_blocks,
                            torch::Tensor                   group_types) {
    GptModelInputs inputs;
    inputs.kv_cache_group_tags = tags;
    if (rank == 0) {
        const auto batch                = blocks.dim() == 3 ? blocks.size(1) : blocks.size(0);
        inputs.combo_tokens             = torch::zeros({batch}, torch::kInt32);
        inputs.input_lengths            = torch::ones({batch}, torch::kInt32);
        inputs.kv_cache_block_id        = std::move(blocks);
        inputs.kv_cache_kernel_block_id = std::move(kernel_blocks);
        inputs.kv_cache_group_types     = std::move(group_types);
    }
    ParallelismConfig config;
    config.tp_size = 2;
    config.tp_rank = rank;
    tpSyncModelInputs(inputs, config);
    py::dict result;
    result["tags"]   = inputs.kv_cache_group_tags;
    result["blocks"] = inputs.kv_cache_block_id;
    result["kernel"] = inputs.kv_cache_kernel_block_id;
    result["types"]  = inputs.kv_cache_group_types;
    return result;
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

struct GroupSpec {
    std::string tag;
    size_t      tokens_per_block;
    size_t      stride_bytes;
};

CacheConfig makeCacheConfig(const std::vector<GroupSpec>& groups) {
    CacheConfig config;
    config.dtype                     = DataType::TYPE_INT8;
    config.layer_num                 = 1;
    config.seq_size_per_block        = groups.front().tokens_per_block;
    config.use_opaque_kv_cache_store = true;

    std::vector<GroupBase>   topology_groups;
    std::vector<std::string> layer_tags;
    topology_groups.reserve(groups.size());
    layer_tags.reserve(groups.size());
    for (const auto& spec : groups) {
        GroupBase group;
        group.tag    = spec.tag;
        group.spec   = std::make_shared<TestCacheSpec>(spec.tag, spec.tokens_per_block, spec.stride_bytes);
        group.policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
        group.policy.explicit_block_num = kPhysicalBlocks;
        group.block_num                 = kPhysicalBlocks;
        topology_groups.push_back(std::move(group));
        layer_tags.push_back(spec.tag);
    }

    LayerBase layer;
    layer.layer_id   = kLayerId;
    layer.group_tags = std::move(layer_tags);
    config.setTopology(std::move(topology_groups), {std::move(layer)});
    return config;
}

// Keep wrapper initialization outside the profiled metadata-only call. This
// exercises the production builder and deferred H2D flush without a model,
// cache allocation, graph capture, or forward synchronization in the fixture.
class AttentionInputBuilder {
public:
    explicit AttentionInputBuilder(py::object py_model) {
        ensureRuntimeInitialized();
        Weights weights;
        weights.layers.resize(1);
        GptModelDescription description;
        description.data_type = DataType::TYPE_BF16;
        GptModelInitParams params{weights, description, std::nullopt};
        params.cache_manager = std::make_shared<KVCacheManager>(
            makeCacheConfig({{"full", 4, 64}}), true, nullptr, KVCacheConfig{}, ParallelismConfig{});
        params.hw_kernel_config.enable_cuda_graph = false;
        model_                                    = std::make_unique<PyWrappedModel>(params, std::move(py_model));
    }

    torch_ext::PyAttentionInputs build(const torch::Tensor& input_lengths,
                                       const torch::Tensor& prefix_lengths,
                                       const torch::Tensor& sequence_lengths,
                                       const torch::Tensor& combo_tokens,
                                       bool                 is_target_verify) {
        GptModelInputs inputs;
        inputs.input_lengths    = input_lengths;
        inputs.prefix_lengths   = prefix_lengths;
        inputs.sequence_lengths = sequence_lengths;
        inputs.combo_tokens     = combo_tokens;
        inputs.is_target_verify = is_target_verify;
        return PyWrappedModelTestPeer::buildAttentionInputs(*model_, inputs);
    }

    py::dict buildCacheStoreInputs(const torch::Tensor& local_lengths,
                                   const torch::Tensor& global_lengths,
                                   const torch::Tensor& prefix_lengths,
                                   const torch::Tensor& block_table_host,
                                   const torch::Tensor& block_table_device) {
        GptModelInputs inputs;
        inputs.input_lengths            = local_lengths;
        inputs.prefix_lengths           = prefix_lengths;
        inputs.sequence_lengths         = torch::empty({0}, torch::kInt32);
        inputs.combo_tokens             = torch::empty({local_lengths.sum().item<int64_t>()}, torch::kInt32);
        inputs.kv_cache_block_id        = block_table_device;
        inputs.kv_cache_kernel_block_id = block_table_device;
        inputs.pd_separation            = true;
        inputs.request_id               = torch::ones({local_lengths.numel()}, torch::kInt64);
        auto host_inputs                = inputs;
        host_inputs.input_lengths       = global_lengths;
        host_inputs.kv_cache_block_id   = block_table_host;
        auto result                     = PyWrappedModelTestPeer::buildCacheStoreInputs(*model_, inputs, host_inputs);
        TORCH_CHECK(result.cache_store_inputs.has_value(), "expected cache-store host metadata");
        const auto& store = result.cache_store_inputs.value();
        py::dict    snapshot;
        snapshot["attention_inputs"]     = py::cast(result);
        snapshot["input_lengths_host"]   = store.input_lengths_host;
        snapshot["prefix_lengths_host"]  = store.prefix_lengths_host;
        snapshot["host_kv_cache_offset"] = store.host_kv_cache_offset;
        return snapshot;
    }

private:
    std::unique_ptr<PyWrappedModel> model_;
};

struct LayoutAndBases {
    GroupedCacheLayerLayout          layout;
    std::map<std::string, uintptr_t> base_addresses;
};

LayoutAndBases makeLayout(const CacheConfig& config) {
    GroupedCacheLayerLayout::GroupLayouts layouts;
    std::map<std::string, uintptr_t>      bases;
    for (const auto& group : config.topology().groups()) {
        if (config.topology().layerIdsForGroup(group.tag).empty()) {
            layouts.emplace(group.tag, CacheLayerLayout(std::vector<BlockBufferPtrInfo>(config.layer_num)));
            continue;
        }
        auto storage =
            torch::zeros({static_cast<int64_t>(kPhysicalBlocks), static_cast<int64_t>(group.kvBlockStrideBytes())},
                         torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        bases.emplace(group.tag, reinterpret_cast<uintptr_t>(storage.data_ptr()));
        layouts.emplace(group.tag,
                        CacheLayerLayout(std::vector<BlockBufferPtrInfo>{{std::move(storage), torch::Tensor()}}));
    }
    return {GroupedCacheLayerLayout(config.topologyPtr(), std::move(layouts)), std::move(bases)};
}

class RecordingCacheStore: public CacheStore {
public:
    struct BlockRecord {
        std::string key;
        uintptr_t   address{0};
        uint32_t    length{0};
    };

    struct StoreRecord {
        std::string              request_id;
        std::vector<BlockRecord> blocks;
    };

    void store(const std::shared_ptr<RequestBlockBuffer>& buffer, CacheStoreStoreDoneCallback callback) override {
        StoreRecord record;
        record.request_id = buffer->getRequestId();
        for (const auto& [key, block] : buffer->getBlocks()) {
            record.blocks.push_back({key, reinterpret_cast<uintptr_t>(block->addr.get()), block->len});
        }
        std::sort(record.blocks.begin(), record.blocks.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.key < rhs.key;
        });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            records_.push_back(std::move(record));
        }
        if (callback) {
            callback(true, CacheStoreErrorCode::None);
        }
    }

    void load(const std::shared_ptr<RequestBlockBuffer>&,
              CacheStoreLoadDoneCallback callback,
              const std::string&,
              uint32_t,
              uint32_t,
              uint32_t,
              int,
              int) override {
        callback(true, CacheStoreErrorCode::None);
    }

    std::shared_ptr<LoadContext> loadBuffers(const std::vector<std::shared_ptr<RequestBlockBuffer>>&,
                                             const std::string&,
                                             uint32_t,
                                             uint32_t,
                                             int64_t,
                                             LoadContext::CheckCancelFunc,
                                             int,
                                             int) override {
        return nullptr;
    }

    std::shared_ptr<StoreContext> storeBuffers(const std::vector<std::shared_ptr<RequestBlockBuffer>>&,
                                               int64_t) override {
        return nullptr;
    }

    std::shared_ptr<RemoteStoreTask>
    submitRemoteStoreTask(const std::shared_ptr<RemoteStoreRequest>&,
                          const std::shared_ptr<CacheStoreRemoteStoreMetricsCollector>&,
                          RemoteStoreTask::CheckCancelFunc) override {
        return nullptr;
    }

    void releaseRemoteStoreTask(const std::shared_ptr<RemoteStoreTask>&) override {}

    bool regUserBuffers(const std::vector<std::shared_ptr<BlockBuffer>>&) override {
        return true;
    }

    std::shared_ptr<BlockBuffer> findUserBuffer(const std::string&) override {
        return nullptr;
    }

    const std::shared_ptr<MemoryUtil>& getMemoryUtil() const override {
        return null_memory_util_;
    }

    void debugInfo() override {}

    std::vector<StoreRecord> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return records_;
    }

private:
    mutable std::mutex          mutex_;
    std::vector<StoreRecord>    records_;
    std::shared_ptr<MemoryUtil> null_memory_util_;
};

torch::Tensor pinnedTensor(const std::vector<int32_t>& values, at::IntArrayRef shape) {
    auto tensor = torch::empty(shape, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    if (!values.empty()) {
        std::memcpy(tensor.data_ptr<int32_t>(), values.data(), values.size() * sizeof(int32_t));
    }
    return tensor;
}

torch::Tensor pinnedLongTensor(const std::vector<int64_t>& values, at::IntArrayRef shape) {
    auto tensor = torch::empty(shape, torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true));
    if (!values.empty()) {
        std::memcpy(tensor.data_ptr<int64_t>(), values.data(), values.size() * sizeof(int64_t));
    }
    return tensor;
}

torch::Tensor pinnedBoolTensor(size_t size, bool value) {
    auto tensor =
        torch::empty({static_cast<int64_t>(size)}, torch::TensorOptions().dtype(torch::kBool).pinned_memory(true));
    std::fill_n(tensor.data_ptr<bool>(), size, value);
    return tensor;
}

GptModelInputs makeInputs(const std::vector<int32_t>&     input_lengths,
                          const std::vector<int64_t>&     request_ids,
                          const std::vector<int64_t>&     cache_keys,
                          size_t                          cache_keys_width,
                          const std::vector<int32_t>&     block_ids,
                          const std::vector<std::string>& group_tags,
                          size_t                          block_table_width,
                          size_t                          global_tokens_per_block,
                          size_t                          global_stride_bytes) {
    const size_t batch_size = input_lengths.size();
    const size_t token_count =
        static_cast<size_t>(std::accumulate(input_lengths.begin(), input_lengths.end(), int32_t{0}));

    std::vector<int32_t> tokens(token_count);
    std::iota(tokens.begin(), tokens.end(), int32_t{1});
    std::vector<int32_t> output_lengths(batch_size, 1);
    std::vector<int32_t> output_indexes;
    output_indexes.reserve(batch_size);
    int32_t token_offset = 0;
    for (const int32_t length : input_lengths) {
        token_offset += length;
        output_indexes.push_back(token_offset - 1);
    }

    GptModelInputs inputs;
    inputs.kv_cache_group_tags = group_tags;
    inputs.combo_tokens        = pinnedTensor(tokens, {static_cast<int64_t>(token_count)});
    inputs.input_lengths       = pinnedTensor(input_lengths, {static_cast<int64_t>(batch_size)});
    inputs.sequence_lengths    = pinnedTensor({}, {0});
    inputs.lm_output_lengths   = pinnedTensor(output_lengths, {static_cast<int64_t>(batch_size)});
    inputs.lm_output_indexes   = pinnedTensor(output_indexes, {static_cast<int64_t>(batch_size)});
    inputs.prefix_lengths      = pinnedTensor(std::vector<int32_t>(batch_size, 0), {static_cast<int64_t>(batch_size)});
    inputs.cache_store_publish_start_tokens =
        pinnedTensor(std::vector<int32_t>(batch_size, 0), {static_cast<int64_t>(batch_size)});
    inputs.kv_cache_block_id        = pinnedTensor(block_ids,
                                                   {static_cast<int64_t>(group_tags.size()),
                                                    static_cast<int64_t>(batch_size),
                                                    static_cast<int64_t>(block_table_width)});
    inputs.kv_cache_kernel_block_id = inputs.kv_cache_block_id.clone().pin_memory();
    inputs.request_id               = pinnedLongTensor(request_ids, {static_cast<int64_t>(batch_size)});
    inputs.request_pd_separation    = pinnedBoolTensor(batch_size, true);
    inputs.cache_keys =
        pinnedLongTensor(cache_keys, {static_cast<int64_t>(batch_size), static_cast<int64_t>(cache_keys_width)});
    inputs.seq_size_per_block        = global_tokens_per_block;
    inputs.kernel_seq_size_per_block = global_tokens_per_block;
    inputs.kv_block_stride_bytes     = global_stride_bytes;
    inputs.kv_scale_stride_bytes     = 0;
    inputs.pd_separation             = true;
    inputs.use_opaque_kv_cache_store = true;
    return inputs;
}

class TestContextParallelProcessor: public IContextParallelProcessor {
public:
    explicit TestContextParallelProcessor(const ParallelismConfig& config,
                                          bool                     report_invalid_num_valid_tokens = false,
                                          bool                     corrupt_restored_width          = false,
                                          bool                     position_aware                  = false):
        IContextParallelProcessor(config),
        report_invalid_num_valid_tokens_(report_invalid_num_valid_tokens),
        corrupt_restored_width_(corrupt_restored_width),
        position_aware_(position_aware) {}

    size_t handleOutputs(torch::Tensor& hidden_states,
                         const GptModelInputs&,
                         const torch_ext::PyContextParallelParams& cp_params,
                         LocalOutputStage /* no collective in this simulated restore */) override {
        ++handle_outputs_call_count_;
        const auto expected_tokens = cp_params.prefill_actual_input_lengths_cpu.sum().item<int64_t>();
        const auto local_tokens    = hidden_states.size(0);
        RTP_LLM_CHECK_WITH_INFO(local_tokens > 0, "test CP restore requires at least one local hidden-state row");
        RTP_LLM_CHECK_WITH_INFO(expected_tokens <= local_tokens * parallelism_config_.tp_size,
                                "test CP restore cannot recover %ld tokens from %ld rows across %ld ranks",
                                expected_tokens,
                                local_tokens,
                                parallelism_config_.tp_size);
        RTP_LLM_CHECK_WITH_INFO(cp_params.prefill_qkv_restore_indice.numel() >= expected_tokens,
                                "test CP restore has only %ld indices for %ld tokens",
                                cp_params.prefill_qkv_restore_indice.numel(),
                                expected_tokens);

        // Simulate deterministic remote rank chunks for the position-aware test model,
        // then apply the same restore indices as the real CP processor. Each remote
        // rank advances the encoded input position by one local chunk.
        std::vector<torch::Tensor> rank_chunks;
        rank_chunks.reserve(static_cast<size_t>(parallelism_config_.tp_size));
        for (int64_t rank = 0; rank < parallelism_config_.tp_size; ++rank) {
            rank_chunks.push_back(position_aware_ ? hidden_states + rank * local_tokens : hidden_states);
        }
        auto all_hidden      = torch::cat(rank_chunks, 0);
        auto restore_indices = cp_params.prefill_qkv_restore_indice.narrow(0, 0, expected_tokens);
        hidden_states        = all_hidden.index_select(0, restore_indices);

        const auto restored_tokens = static_cast<size_t>(hidden_states.size(0));
        const bool packed_capture  = hidden_states.size(1) > 1;
        if (corrupt_restored_width_ && packed_capture) {
            hidden_states = hidden_states.narrow(1, 0, hidden_states.size(1) - 1);
        }
        return report_invalid_num_valid_tokens_ && packed_capture ? restored_tokens - 1 : restored_tokens;
    }

    void handleOutputsLastHidden(torch::Tensor& hidden_states,
                                 const GptModelInputs& inputs,
                                 const torch_ext::PyContextParallelParams& cp_params) override {
        if (position_aware_) {
            RTP_LLM_CHECK_WITH_INFO(handle_outputs_call_count_ == 1, "packed restore must precede last-hidden selection");
            // Select from the same simulated rank chunks as handleOutputs, without restoring all rows.
            const auto& restore = cp_params.prefill_qkv_restore_indice;
            auto indexes = inputs.lm_output_indexes.to(restore.options().dtype(torch::kLong));
            auto rows    = restore.index_select(0, indexes).to(hidden_states.options().dtype(torch::kLong));
            auto local   = rows.remainder(hidden_states.size(0));
            hidden_states = hidden_states.index_select(0, local) + (rows - local).unsqueeze(1).to(hidden_states.scalar_type());
        }
    }

    size_t handleOutputsCallCount() const {
        return handle_outputs_call_count_;
    }

protected:
    bool plan(int               input_length,
              const int*        cpu_src,
              int*              cpu_dst,
              std::vector<int>& shuffle_indices,
              int,
              int,
              int cp_chunk_size,
              int) override {
        for (int i = 0; i < cp_chunk_size; ++i) {
            const bool valid = i < input_length;
            shuffle_indices[static_cast<size_t>(i)] = valid ? i : -1;
            if (cpu_src && valid) {
                cpu_dst[i] = cpu_src[i];
            }
        }
        return true;
    }

    torch::Tensor generateQKVRestoreIndices(const torch::Tensor& chunk_lengths, int cp_size) override {
        const auto count = chunk_lengths.sum().item<int64_t>() * cp_size;
        return torch::arange(count, torch::TensorOptions().dtype(torch::kInt32));
    }

    torch::Tensor
    generateQKVPaddingMask(const torch::Tensor& chunk_lengths, const torch::Tensor&, int cp_size) override {
        const auto count = chunk_lengths.sum().item<int64_t>() * cp_size;
        return torch::ones({count}, torch::TensorOptions().dtype(torch::kBool));
    }

private:
    bool   report_invalid_num_valid_tokens_{false};
    bool   corrupt_restored_width_{false};
    bool   position_aware_{false};
    size_t handle_outputs_call_count_{0};
};

struct Scenario {
    CacheConfig                      manager_config;
    GroupedCacheLayerLayout          layout;
    std::map<std::string, uintptr_t> base_addresses;
    GptModelInputs                   inputs;
    ParallelismConfig                parallelism;
    size_t                           model_id{0};
    std::optional<int>               mtp_cache_config_index;
    bool                             replace_cp_processor{false};
    bool                             report_invalid_num_valid_tokens{false};
    bool                             corrupt_restored_width{false};
    std::vector<int64_t>             capture_layer_ids;
    HiddenStateCaptureDtype          capture_dtype{HiddenStateCaptureDtype::BF16};
    int64_t                          hidden_size{1};
    bool                             install_final_layernorm{false};
    bool                             install_lm_head{false};
    bool                             increment_request_ids_each_forward{false};
};

Scenario makeMultiTagScenario() {
    // Payload rows deliberately differ from topology order.
    auto config = makeCacheConfig({{"linear", 1, 24}, {"full", 2, 16}});
    auto layout = makeLayout(config);
    auto inputs = makeInputs(/*input_lengths=*/{4},
                             /*request_ids=*/{101},
                             /*cache_keys=*/{1001, 1002, 1003, 1004},
                             /*cache_keys_width=*/4,
                             /*block_ids=*/{1, 2, -1, -1, 3, 4, 5, 6},
                             /*group_tags=*/{"full", "linear"},
                             /*block_table_width=*/4,
                             /*global_tokens_per_block=*/2,
                             /*global_stride_bytes=*/24);
    return {std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
}

Scenario makeContextParallelScenario(size_t tp_rank) {
    auto     config = makeCacheConfig({{"linear", 1, 24}, {"full", 2, 16}});
    auto     layout = makeLayout(config);
    auto     inputs = makeInputs(/*input_lengths=*/{6},
                             /*request_ids=*/{301},
                             /*cache_keys=*/{3101, 3102, 3103, 3104, 3105, 3106},
                             /*cache_keys_width=*/6,
                             /*block_ids=*/{3, 4, 5, 6, 7, 8, 1, 2, 3, -1, -1, -1},
                             /*group_tags=*/{"linear", "full"},
                             /*block_table_width=*/6,
                             /*global_tokens_per_block=*/1,
                             /*global_stride_bytes=*/24);
    Scenario scenario{std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
    scenario.parallelism.tp_size                            = 2;
    scenario.parallelism.tp_rank                            = tp_rank;
    scenario.parallelism.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    scenario.parallelism.prefill_cp_config.kv_cache_sharded = false;
    scenario.replace_cp_processor                           = true;
    return scenario;
}

Scenario makeCaptureScenario(bool context_parallel, bool publisher_owner, bool fp8) {
    auto config = makeCacheConfig({{"default", 2, 16}});
    auto layout = makeLayout(config);
    auto inputs =
        makeInputs(/*input_lengths=*/context_parallel ? std::vector<int32_t>{6} : std::vector<int32_t>{2, 3},
                   /*request_ids=*/context_parallel ? std::vector<int64_t>{601} : std::vector<int64_t>{501, 502},
                   /*cache_keys=*/context_parallel ? std::vector<int64_t>{0, 0, 0} : std::vector<int64_t>{0, 0, 0, 0},
                   /*cache_keys_width=*/context_parallel ? 3 : 2,
                   /*block_ids=*/context_parallel ? std::vector<int32_t>{1, 2, 3} : std::vector<int32_t>{1, -1, 2, 3},
                   /*group_tags=*/{"default"},
                   /*block_table_width=*/context_parallel ? 3 : 2,
                   /*global_tokens_per_block=*/2,
                   /*global_stride_bytes=*/16);
    Scenario scenario{std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
    scenario.inputs.skip_lm_head          = true;
    scenario.inputs.capture_hidden_states = true;
    scenario.inputs.pd_separation         = false;
    scenario.capture_layer_ids            = {0, 1};
    scenario.capture_dtype                = fp8 ? HiddenStateCaptureDtype::FP8_E4M3 : HiddenStateCaptureDtype::BF16;
    if (context_parallel) {
        scenario.inputs.need_all_hidden_states        = true;
        scenario.parallelism.tp_size                  = 2;
        scenario.parallelism.tp_rank                  = 0;
        scenario.parallelism.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
        scenario.replace_cp_processor                 = true;
    } else if (!publisher_owner) {
        scenario.parallelism.tp_size = 2;
        scenario.parallelism.tp_rank = 1;
    }
    return scenario;
}

Scenario makeFinalNormParityScenario(bool capture_hidden_states) {
    auto scenario                          = makeCaptureScenario(false, true, false);
    scenario.hidden_size                   = 2;
    scenario.install_final_layernorm       = true;
    scenario.install_lm_head               = true;
    scenario.inputs.skip_lm_head           = false;
    scenario.inputs.need_all_hidden_states = true;
    if (!capture_hidden_states) {
        scenario.inputs.capture_hidden_states = false;
        scenario.capture_layer_ids.clear();
    }
    return scenario;
}

Scenario makeMtpScenario() {
    auto main_config  = makeCacheConfig({{"main", 4, 16}});
    auto draft_config = std::make_shared<CacheConfig>(makeCacheConfig({{"draft", 2, 32}}));
    auto layout       = makeLayout(*draft_config);
    main_config.mtp_sub_configs.push_back(draft_config);
    auto     inputs = makeInputs(/*input_lengths=*/{4},
                             /*request_ids=*/{401},
                             /*cache_keys=*/{4101, 4102},
                             /*cache_keys_width=*/2,
                             /*block_ids=*/{1, 2},
                             /*group_tags=*/{"draft"},
                             /*block_table_width=*/2,
                             /*global_tokens_per_block=*/2,
                             /*global_stride_bytes=*/32);
    Scenario scenario{
        std::move(main_config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
    scenario.model_id               = 7;
    scenario.mtp_cache_config_index = 0;
    return scenario;
}

Scenario makeScenario(const std::string& name) {
    if (name == "cyclic_chunk_views") {
        auto config      = makeCacheConfig({{"swa", 2, 24}, {"full", 2, 16}});
        auto groups      = config.topology().groups();
        auto& swa_group                      = groups.at(config.topology().groupIdForTag("swa"));
        auto& full_group                     = groups.at(config.topology().groupIdForTag("full"));
        swa_group.policy                     = defaultCacheGroupPolicy(CacheGroupType::SWA);
        auto full_spec                      = full_group.spec->clone();
        full_spec->kernel_seq_size_per_block = 1;
        full_group.spec                      = std::move(full_spec);
        config.setTopology(std::move(groups), {LayerBase{kLayerId, {"swa", "full"}}});
        auto layout = makeLayout(config);
        // Both chunk rows use cyclic execution banks, but only the final
        // SWA row exposes its owned tail blocks to cache-store publication.
        auto inputs                             = makeInputs(/*input_lengths=*/{4, 4},
                                 /*request_ids=*/{301, 302},
                                 /*cache_keys=*/{3101, 3102, 3103, 3104, 3201, 3202, 0, 0},
                                 /*cache_keys_width=*/4,
                                 /*block_ids=*/{-1, -1, 3, 4, -1, -1, -1, -1, 1, 2, 3, 4, 5, 6, 0, 0},
                                 /*group_tags=*/{"swa", "full"},
                                 /*block_table_width=*/4,
                                 /*global_tokens_per_block=*/2,
                                 /*global_stride_bytes=*/24);
        inputs.prefix_lengths                   = pinnedTensor({4, 0}, {2});
        inputs.cache_store_publish_start_tokens = pinnedTensor({4, 0}, {2});
        inputs.kv_cache_kernel_block_id         = pinnedTensor(
            {3, 4, 3, 4, 0, 0, 0, 0, 5, 6, 5, 6, 0, 0, 0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 0, 0, 0},
            {2, 2, 8});
        return {std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
    }
    if (name == "cuda_lengths_host_prefix") {
        auto config           = makeCacheConfig({{"full", 128, 256}});
        auto layout           = makeLayout(config);
        auto inputs           = makeInputs({1, 3, 4},
                                           {501, 502, 503},
                                           std::vector<int64_t>(24, 0),
                                           8,
                                           std::vector<int32_t>(24, 1),
                                           {"full"},
                                           8,
                                           128,
                                           256);
        inputs.input_lengths  = inputs.input_lengths.cuda();
        inputs.prefix_lengths = pinnedTensor({128, 256, 512}, {3});
        inputs.pd_separation  = false;
        Scenario scenario{
            std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
        return scenario;
    }
    if (name == "cuda_spec_decode_verify" || name == "cuda_spec_decode_update" || name == "cuda_spec_decode_context") {
        constexpr int64_t    batch       = 9;
        constexpr int32_t    query_width = 4;
        auto                 config      = makeCacheConfig({{"full", 128, 256}});
        auto                 layout      = makeLayout(config);
        std::vector<int64_t> request_ids(batch);
        std::iota(request_ids.begin(), request_ids.end(), int64_t{501});
        const std::vector<int32_t> input_lengths(batch, query_width);
        const std::vector<int64_t> cache_keys(batch, 0);
        const std::vector<int32_t> block_ids(batch, 1);
        auto inputs = makeInputs(input_lengths, request_ids, cache_keys, 1, block_ids, {"full"}, 1, 128, 256);
        std::vector<int32_t> prefixes(batch);
        std::iota(prefixes.begin(), prefixes.end(), int32_t{16});
        inputs.input_lengths    = inputs.input_lengths.cuda();
        inputs.prefix_lengths   = pinnedTensor(prefixes, {batch}).cuda();
        inputs.is_target_verify = name == "cuda_spec_decode_verify";
        inputs.is_draft_extend  = name == "cuda_spec_decode_update";
        inputs.pd_separation    = false;
        Scenario scenario{
            std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
        scenario.parallelism.role_type = RoleType::DECODE;
        return scenario;
    }
    if (name == "mtp_placeholders" || name == "mtp_placeholders_extra_payload" || name == "mtp_missing_placeholder"
        || name == "single_model_extra_payload") {
        const bool single_group = name == "single_model_extra_payload";
        auto       main_config  = makeCacheConfig({{"unused", 2, 16}, {"draft", 2, 32}, {"other", 2, 24}});
        auto       draft_config = std::make_shared<CacheConfig>(makeCacheConfig({{"draft", 2, 32}}));
        if (!single_group) {
            draft_config->setTopology(main_config.topology().groups(), {LayerBase{kLayerId, {"draft"}}});
        }
        auto layout = makeLayout(*draft_config);
        main_config.mtp_sub_configs.push_back(draft_config);
        auto inputs = makeInputs(/*input_lengths=*/{4},
                                 /*request_ids=*/{401},
                                 /*cache_keys=*/{4101, 4102},
                                 /*cache_keys_width=*/2,
                                 /*block_ids=*/{5, 6, 1, 2, 3, 4},
                                 /*group_tags=*/{"other", "draft", "unused"},
                                 /*block_table_width=*/2,
                                 /*global_tokens_per_block=*/2,
                                 /*global_stride_bytes=*/16);
        if (name == "mtp_placeholders_extra_payload") {
            inputs.kv_cache_group_tags.push_back("target_only");
            inputs.kv_cache_block_id =
                torch::cat({inputs.kv_cache_block_id, pinnedTensor({7, 0}, {1, 1, 2})}, 0).pin_memory();
        } else if (name == "mtp_missing_placeholder") {
            inputs.kv_cache_group_tags = {"other", "draft"};
            inputs.kv_cache_block_id   = inputs.kv_cache_block_id.narrow(0, 0, 2);
        }
        inputs.kv_cache_kernel_block_id = inputs.kv_cache_block_id.clone().pin_memory();
        Scenario scenario{
            std::move(main_config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
        scenario.model_id               = 7;
        scenario.mtp_cache_config_index = 0;
        return scenario;
    }
    if (name == "duplicate_tags" || name == "empty_tag" || name == "missing_tags" || name == "unknown_tag"
        || name == "physical_group_mismatch" || name == "type_group_mismatch" || name == "multi_group_2d") {
        auto scenario = makeMultiTagScenario();
        if (name == "duplicate_tags") {
            scenario.inputs.kv_cache_group_tags = {"full", "full"};
        } else if (name == "empty_tag") {
            scenario.inputs.kv_cache_group_tags = {"full", ""};
        } else if (name == "missing_tags") {
            scenario.inputs.kv_cache_group_tags.clear();
        } else if (name == "unknown_tag") {
            scenario.inputs.kv_cache_group_tags = {"full", "unknown"};
        } else if (name == "physical_group_mismatch") {
            scenario.inputs.kv_cache_block_id = scenario.inputs.kv_cache_block_id.narrow(0, 0, 1);
        } else if (name == "type_group_mismatch") {
            scenario.inputs.kv_cache_group_types = torch::zeros({1}, torch::kInt32);
        } else {
            scenario.inputs.kv_cache_block_id        = scenario.inputs.kv_cache_block_id[0];
            scenario.inputs.kv_cache_kernel_block_id = scenario.inputs.kv_cache_kernel_block_id[0];
        }
        return scenario;
    }
    if (name == "single_group_2d" || name == "single_group_2d_no_tags" || name == "single_group_2d_unknown_tag") {
        auto scenario                            = makeMtpScenario();
        scenario.inputs.kv_cache_block_id        = scenario.inputs.kv_cache_block_id.squeeze(0);
        scenario.inputs.kv_cache_kernel_block_id = scenario.inputs.kv_cache_kernel_block_id.squeeze(0);
        if (name == "single_group_2d_no_tags") {
            scenario.inputs.kv_cache_group_tags.clear();
        } else if (name == "single_group_2d_unknown_tag") {
            scenario.inputs.kv_cache_group_tags = {"unknown"};
        }
        return scenario;
    }
    if (name == "multi_tag") {
        return makeMultiTagScenario();
    }
    if (name == "cp_actual_lengths_rank0") {
        return makeContextParallelScenario(/*tp_rank=*/0);
    }
    if (name == "cp_actual_lengths_rank1") {
        return makeContextParallelScenario(/*tp_rank=*/1);
    }
    if (name == "mtp_sub_config") {
        return makeMtpScenario();
    }
    if (name == "prefill_only_pd") {
        auto scenario                = makeMultiTagScenario();
        scenario.inputs.skip_lm_head = true;
        return scenario;
    }
    if (name == "pp_boundary") {
        auto scenario                = makeMultiTagScenario();
        scenario.parallelism.pp_size = 3;
        scenario.parallelism.pp_rank = 1;
        const auto rows              = scenario.inputs.combo_tokens.numel();
        const auto hidden =
            torch::arange(rows, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA)).reshape({rows, 1});
        scenario.inputs.pp_intermediates = {{"hidden_states", hidden},
                                            {"residual", hidden + 10},
                                            {"mtp_aux_hidden_states", torch::cat({hidden + 20, hidden + 30}, 1)}};
        scenario.inputs.engram_token_windows =
            torch::arange(rows * 2, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true)).reshape({rows, 2});
        scenario.inputs.need_all_logits        = false;
        scenario.inputs.need_all_hidden_states = false;
        return scenario;
    }
    if (name == "sp_pp_boundary" || name == "sp_pp_boundary_mismatch" || name == "sp_pp_boundary_0d_mismatch"
        || name == "sp_pp_tail") {
        auto     config = makeCacheConfig({{"default", 2, 16}});
        auto     layout = makeLayout(config);
        auto     inputs = makeInputs(/*input_lengths=*/{2, 3},
                                 /*request_ids=*/{501, 502},
                                 /*cache_keys=*/{5001, 5002, 5003, 5004},
                                 /*cache_keys_width=*/2,
                                 /*block_ids=*/{1, -1, 2, 3},
                                 /*group_tags=*/{"default"},
                                 /*block_table_width=*/2,
                                 /*global_tokens_per_block=*/2,
                                 /*global_stride_bytes=*/16);
        Scenario scenario{
            std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
        scenario.parallelism.tp_size = 2;
        scenario.parallelism.pp_size = 3;
        scenario.parallelism.pp_rank = name == "sp_pp_tail" ? 2 : 1;
        const int64_t logical_rows   = scenario.inputs.combo_tokens.numel();  // 5 -> padded 6 -> rank-local 3
        if (name == "sp_pp_boundary_0d_mismatch") {
            scenario.inputs.pp_intermediates = {
                {"hidden_states",
                 torch::tensor(1.0f, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA))}};
        } else {
            const int64_t inter_rows = name == "sp_pp_boundary_mismatch" ? logical_rows : 3;
            const auto    hidden =
                torch::arange(inter_rows, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA))
                    .reshape({inter_rows, 1});
            scenario.inputs.pp_intermediates = {{"hidden_states", hidden},
                                                {"residual", hidden + 10},
                                                {"mtp_aux_hidden_states", torch::cat({hidden + 20, hidden + 30}, 1)}};
        }
        scenario.inputs.engram_token_windows =
            torch::arange(logical_rows * 2, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true))
                .reshape({logical_rows, 2});
        scenario.inputs.skip_lm_head           = name == "sp_pp_tail";
        scenario.inputs.need_all_logits        = false;
        scenario.inputs.need_all_hidden_states = name == "sp_pp_tail";
        return scenario;
    }
    if (name == "sp_pp_target_verify_boundary" || name == "sp_pp_target_verify_tail") {
        auto config             = makeCacheConfig({{"default", 2, 16}});
        auto layout             = makeLayout(config);
        auto inputs             = makeInputs(/*input_lengths=*/{3, 3, 3},
                                 /*request_ids=*/{601, 602, 603},
                                 /*cache_keys=*/{6001, 6002, 6003, 6004, 6005, 6006},
                                 /*cache_keys_width=*/2,
                                 /*block_ids=*/{1, 2, 1, 2, 1, 2},
                                 /*group_tags=*/{"default"},
                                 /*block_table_width=*/2,
                                 /*global_tokens_per_block=*/2,
                                 /*global_stride_bytes=*/16);
        inputs.is_target_verify = true;
        inputs.prefix_lengths   = pinnedTensor({1, 1, 1}, {3});
        inputs.pd_separation    = false;
        Scenario scenario{
            std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
        scenario.parallelism.tp_size = 2;
        scenario.parallelism.pp_size = 3;
        scenario.parallelism.pp_rank = name == "sp_pp_target_verify_tail" ? 2 : 1;
        // 3 requests x width 3 = 9 logical -> padded 4 x 3 = 12 -> rank-local 6
        const auto hidden =
            torch::arange(6, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA)).reshape({6, 1});
        scenario.inputs.pp_intermediates       = {{"hidden_states", hidden}, {"residual", hidden + 10}};
        scenario.inputs.skip_lm_head           = name == "sp_pp_target_verify_tail";
        scenario.inputs.need_all_logits        = false;
        scenario.inputs.need_all_hidden_states = name == "sp_pp_target_verify_tail";
        return scenario;
    }
    if (name == "sp_pp_decode_boundary") {
        auto config                    = makeCacheConfig({{"default", 2, 16}});
        auto layout                    = makeLayout(config);
        auto inputs                    = makeInputs(/*input_lengths=*/{1, 1, 1},
                                 /*request_ids=*/{701, 702, 703},
                                 /*cache_keys=*/{7001, 7002, 7003, 7004, 7005, 7006},
                                 /*cache_keys_width=*/2,
                                 /*block_ids=*/{1, 2, 1, 2, 1, 2},
                                 /*group_tags=*/{"default"},
                                 /*block_table_width=*/2,
                                 /*global_tokens_per_block=*/2,
                                 /*global_stride_bytes=*/16);
        inputs.sequence_lengths        = pinnedTensor({2, 2, 2}, {3});
        inputs.sequence_lengths_plus_1 = pinnedTensor({3, 3, 3}, {3});
        inputs.prefix_lengths          = pinnedTensor({}, {0});
        inputs.pd_separation           = false;
        Scenario scenario{
            std::move(config), std::move(layout.layout), std::move(layout.base_addresses), std::move(inputs)};
        scenario.parallelism.tp_size = 4;
        scenario.parallelism.pp_size = 3;
        scenario.parallelism.pp_rank = 1;
        // 3 decode requests x 1 = 3 logical -> padded 4 -> rank-local 1
        const auto hidden =
            torch::arange(1, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA)).reshape({1, 1});
        scenario.inputs.pp_intermediates       = {{"hidden_states", hidden}, {"residual", hidden + 10}};
        scenario.inputs.need_all_logits        = false;
        scenario.inputs.need_all_hidden_states = false;
        return scenario;
    }
    if (name == "sp_pp_boundary_aligned" || name == "sp_pp_boundary_aligned_mismatch") {
        auto scenario                = makeMultiTagScenario();
        scenario.parallelism.tp_size = 2;
        scenario.parallelism.pp_size = 3;
        scenario.parallelism.pp_rank = 1;
        const int64_t logical_rows   = scenario.inputs.combo_tokens.numel();  // 4 -> padded 4 -> rank-local 2
        const int64_t inter_rows     = name == "sp_pp_boundary_aligned_mismatch" ? logical_rows : 2;
        const auto    hidden =
            torch::arange(inter_rows, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA))
                .reshape({inter_rows, 1});
        scenario.inputs.pp_intermediates       = {{"hidden_states", hidden}, {"residual", hidden + 10}};
        scenario.inputs.need_all_logits        = false;
        scenario.inputs.need_all_hidden_states = false;
        return scenario;
    }
    if (name == "prefill_only_pd_cache_store_disabled") {
        auto scenario                 = makeMultiTagScenario();
        scenario.inputs.pd_separation = true;
        return scenario;
    }
    if (name == "capture_bf16") {
        return makeCaptureScenario(false, true, false);
    }
    if (name == "capture_cuda_lengths") {
        auto scenario                 = makeCaptureScenario(false, true, false);
        scenario.inputs.input_lengths = scenario.inputs.input_lengths.cuda();
        return scenario;
    }
    if (name == "final_norm_parity_capture_off" || name == "final_norm_parity_capture_on") {
        return makeFinalNormParityScenario(name == "final_norm_parity_capture_on");
    }
    if (name == "capture_explicit_off") {
        auto scenario                         = makeCaptureScenario(false, true, false);
        scenario.inputs.capture_hidden_states = false;
        return scenario;
    }
    if (name == "capture_with_lm_head" || name == "capture_submit_fatal" || name == "capture_reject_fatal") {
        auto scenario                = makeCaptureScenario(false, true, false);
        scenario.inputs.skip_lm_head = false;
        scenario.install_lm_head     = true;
        return scenario;
    }
    if (name == "capture_async_history") {
        auto scenario                               = makeCaptureScenario(false, true, false);
        scenario.increment_request_ids_each_forward = true;
        return scenario;
    }

    if (name == "capture_non_4096_hidden") {
        auto scenario        = makeCaptureScenario(false, true, false);
        scenario.hidden_size = 2048;
        return scenario;
    }
    if (name == "capture_bf16_tp") {
        auto scenario                = makeCaptureScenario(false, true, false);
        scenario.parallelism.tp_size = 2;
        return scenario;
    }
    if (name == "capture_bf16_sp_padding") {
        auto scenario                = makeCaptureScenario(false, true, false);
        scenario.parallelism.tp_size = 2;
        return scenario;
    }

    if (name == "capture_non_owner") {
        return makeCaptureScenario(false, false, false);
    }
    if (name == "capture_fp8") {
        return makeCaptureScenario(false, true, true);
    }
    if (name == "capture_fp8_tp") {
        auto scenario                = makeCaptureScenario(false, true, true);
        scenario.parallelism.tp_size = 2;
        return scenario;
    }
    if (name == "capture_cp_last_hidden") {
        auto scenario                          = makeCaptureScenario(true, true, false);
        scenario.inputs.need_all_logits        = false;
        scenario.inputs.need_all_hidden_states = false;
        return scenario;
    }
    if (name == "capture_cp" || name == "capture_cp_non_owner") {
        auto scenario = makeCaptureScenario(true, true, false);
        scenario.parallelism.tp_rank = name == "capture_cp_non_owner" ? 1 : 0;
        return scenario;
    }
    if (name == "capture_cp_invalid_num_valid_tokens") {
        auto scenario                            = makeCaptureScenario(true, true, false);
        scenario.report_invalid_num_valid_tokens = true;
        return scenario;
    }
    if (name == "capture_cp_malformed_layout") {
        return makeCaptureScenario(true, true, false);
    }
    if (name == "capture_cp_malformed_restored_width") {
        auto scenario                   = makeCaptureScenario(true, true, false);
        scenario.corrupt_restored_width = true;
        return scenario;
    }
    if (name == "capture_duplicate_layer_id") {
        auto scenario              = makeCaptureScenario(false, true, false);
        scenario.capture_layer_ids = {0, 0};
        return scenario;
    }
    if (name == "capture_invalid_dtype") {
        auto scenario          = makeCaptureScenario(false, true, false);
        scenario.capture_dtype = static_cast<HiddenStateCaptureDtype>(99);
        return scenario;
    }
    if (name == "capture_negative_request_id") {
        auto scenario              = makeCaptureScenario(false, true, false);
        scenario.inputs.request_id = pinnedLongTensor({-1, 502}, {2});
        return scenario;
    }
    if (name == "capture_duplicate_request_id") {
        auto scenario              = makeCaptureScenario(false, true, false);
        scenario.inputs.request_id = pinnedLongTensor({501, 501}, {2});
        return scenario;
    }
    if (name == "capture_prepare_failure_tp") {
        auto scenario                = makeCaptureScenario(false, true, false);
        scenario.parallelism.tp_size = 2;
        auto indices                 = torch::tensor({0, 1}, torch::kInt64).reshape({1, 2});
        auto values                  = torch::tensor({501, 502}, torch::kInt64);
        scenario.inputs.request_id   = torch::sparse_coo_tensor(indices, values, {2}).coalesce();
        return scenario;
    }
    if (name == "capture_prepare_failure_non_owner") {
        auto scenario              = makeCaptureScenario(false, false, false);
        auto indices               = torch::tensor({0, 1}, torch::kInt64).reshape({1, 2});
        auto values                = torch::tensor({501, 502}, torch::kInt64);
        scenario.inputs.request_id = torch::sparse_coo_tensor(indices, values, {2}).coalesce();
        return scenario;
    }

    throw std::invalid_argument("unknown PyWrappedModel cache-store integration scenario: " + name);
}

py::dict serializeResult(const RecordingCacheStore&              store,
                         const std::map<std::string, uintptr_t>& base_addresses,
                         const GptModelOutputs&                  output) {
    py::list records;
    auto     snapshot = store.snapshot();
    std::sort(snapshot.begin(), snapshot.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.request_id != rhs.request_id) {
            return lhs.request_id < rhs.request_id;
        }
        const auto lhs_key = lhs.blocks.empty() ? std::string() : lhs.blocks.front().key;
        const auto rhs_key = rhs.blocks.empty() ? std::string() : rhs.blocks.front().key;
        return lhs_key < rhs_key;
    });
    for (const auto& record : snapshot) {
        py::dict serialized_record;
        serialized_record["request_id"] = record.request_id;
        py::list blocks;
        for (const auto& block : record.blocks) {
            py::dict serialized_block;
            serialized_block["key"]     = block.key;
            serialized_block["address"] = py::int_(block.address);
            serialized_block["length"]  = block.length;
            blocks.append(std::move(serialized_block));
        }
        serialized_record["blocks"] = std::move(blocks);
        records.append(std::move(serialized_record));
    }

    py::dict bases;
    for (const auto& [tag, address] : base_addresses) {
        bases[py::str(tag)] = py::int_(address);
    }
    py::dict result;
    result["records"]          = std::move(records);
    result["base_addresses"]   = std::move(bases);
    result["logits_defined"]   = output.logits.defined();
    result["hidden_width"]     = output.all_hidden_states.defined() ? output.all_hidden_states.size(1) : 0;
    result["pp_intermediates"] = output.pp_intermediates;
    result["mtp_target_hidden_states"] =
        output.mtp_target_hidden_states.defined() ? py::cast(output.mtp_target_hidden_states) : py::none();
    result["logits"] = output.logits.defined() ? py::cast(output.logits.cpu()) : py::none();
    return result;
}

// Exercise startup without a CUDA runtime; the Python fixture supplies the store.
py::dict drainCapturePublisherWithoutClose() {
    FakeMetricsReporter         fake_metrics_reporter;
    HiddenStateCapturePublisher publisher(/*layer_count=*/2,
                                          /*hidden_size=*/1,
                                          HiddenStateCaptureDtype::BF16,
                                          torch::kFloat16,
                                          /*owner=*/true,
                                          /*local_rank=*/0,
                                          fake_metrics_reporter.reporter(),
                                          HiddenStateCaptureLimits{},
                                          {0, 1});
    py::dict result;
    result["drained"] = PyWrappedModelTestPeer::waitCaptureDrain(publisher, std::chrono::seconds(10));
    // Inspect before destruction invokes the real shutdown flush/close.
    auto mooncake              = py::module_::import("torchspec.transfer.mooncake");
    auto stores                = mooncake.attr("EagleMooncakeStore").attr("instances").cast<py::list>();
    result["flushed_at_drain"] = stores[stores.size() - 1].attr("flushed");
    result["closed_at_drain"]  = stores[stores.size() - 1].attr("closed");
    return result;
}

py::dict closeCapturePublisherWithoutGil() {
    FakeMetricsReporter         fake_metrics_reporter;
    HiddenStateCapturePublisher publisher(/*layer_count=*/2,
                                          /*hidden_size=*/1,
                                          HiddenStateCaptureDtype::BF16,
                                          torch::kFloat16,
                                          /*owner=*/true,
                                          /*local_rank=*/0,
                                          fake_metrics_reporter.reporter(),
                                          HiddenStateCaptureLimits{},
                                          {0, 1});
    {
        py::gil_scoped_release release;
        publisher.flushAndClose();
        publisher.flushAndClose();
    }
    py::dict result;
    result["closed_without_gil"] = true;
    return result;
}

py::dict initializeCapturePublisher() {
    FakeMetricsReporter fake_metrics_reporter;
    py::dict            result;
    result["error"] = "";
    try {
        HiddenStateCapturePublisher publisher(/*layer_count=*/2,
                                              /*hidden_size=*/1,
                                              HiddenStateCaptureDtype::BF16,
                                              torch::kFloat16,
                                              /*owner=*/true,
                                              /*local_rank=*/0,
                                              fake_metrics_reporter.reporter(),
                                              HiddenStateCaptureLimits{},
                                              {0, 1});
        if (!PyWrappedModelTestPeer::waitCaptureDrain(publisher, std::chrono::seconds(10))) {
            throw std::runtime_error("publisher initialization did not finish");
        }
        result["error"] = publisher.diagnostic();
        publisher.flushAndClose();
    } catch (const std::exception& error) {
        result["error"] = error.what();
    }
    auto metrics                   = fake_metrics_reporter.snapshotHiddenStateCaptureMetrics();
    result["capture_metrics"]      = metrics[0];
    result["capture_metric_types"] = metrics[1];
    return result;
}

py::list runTpSyncModelInputsScenario(int64_t                                   tp_rank,
                                      int64_t                                   tp_size,
                                      const std::vector<std::pair<bool, bool>>& flags,
                                      bool                                      skip_run,
                                      bool                                      initial_flags,
                                      bool                                      grouped_cache) {
    ParallelismConfig parallelism;
    parallelism.tp_rank = tp_rank;
    parallelism.tp_size = tp_size;
    GptModelInputs inputs;
    inputs.skip_lm_head          = initial_flags;
    inputs.capture_hidden_states = initial_flags;
    if (grouped_cache && !skip_run) {
        // Producers publish canonical payload rows on every rank.
        inputs.kv_cache_group_tags = {"full", "linear"};
        if (tp_rank == 0) {
            inputs.kv_cache_block_id        = pinnedTensor({11, 12, 31, 32}, {2, 1, 2});
            inputs.kv_cache_kernel_block_id = pinnedTensor({111, 112, 131, 132}, {2, 1, 2});
            inputs.kv_cache_group_types     = pinnedTensor({1, 0}, {2});
            inputs.kv_cache_update_mapping  = pinnedTensor({1, 3, 4, 0, 1, 2}, {2, 3});
        }
    }
    if (tp_rank == 0 && !skip_run) {
        inputs.combo_tokens          = pinnedTensor({7, 8, 9}, {3});
        inputs.input_lengths         = pinnedTensor({3}, {1});
        inputs.sequence_lengths      = pinnedTensor({}, {0});
        inputs.prefix_lengths        = pinnedTensor({0}, {1});
        inputs.lm_output_indexes     = pinnedTensor({2}, {1});
        inputs.request_id            = pinnedLongTensor({42}, {1});
        inputs.request_pd_separation = torch::zeros({1}, torch::TensorOptions(torch::kBool).pinned_memory(true));
    }

    py::list results;
    for (const auto& [skip_lm_head, capture_hidden_states] : flags) {
        // Non-root starts with no stream input and retains the previous round's execution flags.
        inputs.skip_run = tp_rank == 0 ? skip_run : true;
        if (tp_rank == 0) {
            inputs.skip_lm_head          = skip_lm_head;
            inputs.capture_hidden_states = capture_hidden_states;
        }
        tpSyncModelInputs(inputs, parallelism);
        py::dict result;
        result["skip_lm_head"]          = inputs.skip_lm_head;
        result["capture_hidden_states"] = inputs.capture_hidden_states;
        result["skip_run"]              = inputs.skip_run;
        result["combo_tokens"]  = inputs.combo_tokens.defined() ? py::cast(inputs.combo_tokens.clone()) : py::none();
        result["input_lengths"] = inputs.input_lengths.defined() ? py::cast(inputs.input_lengths.clone()) : py::none();
        result["request_id"]    = inputs.request_id.defined() ? py::cast(inputs.request_id.clone()) : py::none();
        if (grouped_cache) {
            result["group_tags"] = inputs.kv_cache_group_tags;
            result["physical"] =
                inputs.kv_cache_block_id.defined() ? py::cast(inputs.kv_cache_block_id.clone()) : py::none();
            result["kernel"] = inputs.kv_cache_kernel_block_id.defined() ?
                                   py::cast(inputs.kv_cache_kernel_block_id.clone()) :
                                   py::none();
            result["group_types"] =
                inputs.kv_cache_group_types.defined() ? py::cast(inputs.kv_cache_group_types.clone()) : py::none();
            result["copy_mapping"] = inputs.kv_cache_update_mapping.defined() ?
                                         py::cast(inputs.kv_cache_update_mapping.clone()) :
                                         py::none();
        }
        results.append(std::move(result));
    }
    return results;
}

py::dict runPyWrappedModelCacheStoreScenario(py::object         py_model,
                                             const std::string& scenario_name,
                                             size_t             forward_count,
                                             bool               capture_only_first_forward,
                                             py::object         after_forward,
                                             bool               cancel_capture_after_admission,
                                             py::object         after_capture_setup,
                                             bool               owns_py_model,
                                             py::object         capture_plan) {
    ensureRuntimeInitialized();

    RTP_LLM_CHECK_WITH_INFO(forward_count > 0, "forward_count must be positive");

    const bool inspect_padding  = scenario_name.rfind("request_padding ", 0) == 0;
    const bool cacheless_warmup = scenario_name == "cacheless_warmup";
    const bool inspect_final_norm_parity =
        scenario_name == "final_norm_parity_capture_off" || scenario_name == "final_norm_parity_capture_on";
    const bool eplb_phase     = scenario_name == "eplb_prefill_then_verify";
    const auto input_scenario = (inspect_padding || cacheless_warmup || eplb_phase) ? "multi_tag" : scenario_name;
    auto       scenario       = makeScenario(input_scenario);
    if (!capture_plan.is_none()) {
        auto plan = capture_plan.cast<py::dict>();
        scenario.parallelism.tp_size = plan["tp_size"].cast<int64_t>();
        scenario.parallelism.tp_rank = plan["tp_rank"].cast<int64_t>();
        scenario.capture_layer_ids   = plan["layers"].cast<std::vector<int64_t>>();
    }
    if (scenario_name == "capture_bf16_sp_padding" || scenario_name.rfind("sp_pp_", 0) == 0) {
        py_model.attr("requires_sequence_parallel_padding") = true;
    }
    if (inspect_padding) {
        py_model.attr("requires_sequence_parallel_padding") = true;
        std::istringstream parameters(scenario_name);
        std::string        name;
        int                tp = 0, batch = 0, width = 0, prefill = 0, grouped = 0, update = 0, pos_factor = 1;
        parameters >> name >> tp >> batch >> width >> prefill >> grouped >> update;
        if (!(parameters >> pos_factor)) {
            pos_factor = 1;
        }
        RTP_LLM_CHECK_WITH_INFO(parameters.eof() || parameters, "invalid request padding test geometry");
        RTP_LLM_CHECK_WITH_INFO(batch > 0 && width > 0 && pos_factor > 0, "invalid request padding test geometry");
        scenario.parallelism.tp_size  = tp;
        const int  tokens             = batch * width + prefill;
        const auto host               = torch::TensorOptions(torch::kInt32).pinned_memory(true);
        scenario.inputs.input_lengths = torch::full({batch}, width, host);
        if (prefill)
            scenario.inputs.input_lengths[0] += 1;
        scenario.inputs.prefix_lengths =
            (prefill || width > 1) ? torch::full({batch}, 65535, host) : torch::empty({0}, host);
        scenario.inputs.sequence_lengths =
            (!prefill && width == 1) ? torch::full({batch}, 65535, host) : torch::empty({0}, host);
        scenario.inputs.sequence_lengths_plus_1 = torch::full({batch}, 65536, host);
        scenario.inputs.combo_tokens            = torch::arange(tokens, host);
        scenario.inputs.combo_position_ids      = torch::arange(tokens * pos_factor, host);
        scenario.inputs.text_tokens_mask        = torch::ones({tokens}, host);
        scenario.inputs.last_hidden_states =
            torch::arange(tokens * 2, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({tokens, 2});
        scenario.inputs.lm_output_indexes        = torch::arange(batch, host) * width + width - 1 + prefill;
        scenario.inputs.is_target_verify         = !prefill && width > 1 && !update;
        scenario.inputs.is_draft_extend          = !prefill && update;
        scenario.inputs.kv_cache_block_id        = torch::arange(2 * batch * 3, host).reshape({2, batch, 3}) + 1;
        scenario.inputs.kv_cache_kernel_block_id = scenario.inputs.kv_cache_block_id + 100;
        if (!grouped) {
            scenario.inputs.kv_cache_block_id        = scenario.inputs.kv_cache_block_id[0];
            scenario.inputs.kv_cache_kernel_block_id = scenario.inputs.kv_cache_kernel_block_id[0];
        }
    }
    auto                cache_store = std::make_shared<RecordingCacheStore>();
    FakeMetricsReporter fake_metrics_reporter;
    const auto&         metrics_reporter = fake_metrics_reporter.reporter();
    auto                manager          = std::make_shared<KVCacheManager>(scenario.manager_config,
                                                    /*warmup=*/true,
                                                    /*metrics_reporter=*/nullptr,
                                                    KVCacheConfig{},
                                                    scenario.parallelism);
    manager->setCacheStore(cache_store);

    Weights weights;
    weights.layers.resize(scenario.capture_layer_ids.empty() ? 1 : 2);
    if (scenario.install_final_layernorm) {
        auto final_layernorm = std::make_shared<LayerNormWeights>();
        final_layernorm->gamma =
            torch::tensor({0.5f, 1.5f}, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA));
        weights.final_layernorm = std::move(final_layernorm);
    }
    if (scenario.install_lm_head) {
        auto lm_head = std::make_shared<DenseWeights>();
        lm_head->kernel =
            torch::ones({2, scenario.hidden_size}, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA));
        weights.lm_head = std::move(lm_head);
    }
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_FP16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = scenario.hidden_size;
    if (!capture_plan.is_none()) {
        auto plan = capture_plan.cast<py::dict>();
        if (plan.contains("model_dtype")) {
            description.data_type = static_cast<DataType>(plan["model_dtype"].cast<int>());
        }
    }
    if (eplb_phase) {
        description.ffn_conf.moe_configs = MoeConfigs{2, 0, 1};
        scenario.parallelism.role_type   = RoleType::PDFUSION;
    }

    GptModelInitParams params{weights,
                              description,
                              cacheless_warmup ? std::nullopt : std::make_optional(scenario.layout),
                              scenario.model_id,
                              scenario.parallelism,
                              HWKernelConfig{},
                              ProfilingDebugLoggingConfig{},
                              RuntimeConfig{/*max_generate_batch_size=*/32},
                              ConcurrencyConfig{},
                              SpeculativeExecutionConfig{},
                              /*max_seq_len=*/scenario_name.find("cuda_lengths_host_prefix") == 0 ? 1024 : 64,
                              scenario.hidden_size,
                              manager,
                              scenario.mtp_cache_config_index,
                              /*hc_mult=*/1,
                              metrics_reporter,
                              /*kernel_block_table_width=*/0,
                              scenario.capture_layer_ids,
                              scenario.capture_dtype};
    params.owns_py_model = owns_py_model;
    if (!capture_plan.is_none()) {
        auto plan = capture_plan.cast<py::dict>();
        if (plan.contains("accuracy_check_mode")) {
            params.accuracy_check_mode = plan["accuracy_check_mode"].cast<bool>();
        }
        if (plan.contains("dtype")) {
            params.hidden_state_capture_dtype = static_cast<HiddenStateCaptureDtype>(plan["dtype"].cast<int>());
        }
        if (plan.contains("fp8") && plan["fp8"].cast<bool>()) {
            params.hidden_state_capture_dtype = HiddenStateCaptureDtype::FP8_E4M3;
        }
        if (plan.contains("hidden_size")) {
            params.hidden_size = plan["hidden_size"].cast<int64_t>();
        }
    }
    if (eplb_phase) {
        params.eplb_config.eplb_mode              = EplbMode::ALL;
        params.eplb_config.eplb_update_time       = 1;
        params.eplb_config.eplb_stats_window_size = 1;
    }
    if (cacheless_warmup) {
        params.cache_manager                     = nullptr;
        scenario.inputs.warmup                   = true;
        scenario.inputs.kv_cache_block_id        = torch::Tensor();
        scenario.inputs.kv_cache_kernel_block_id = torch::Tensor();
    }

    GptModelOutputs            output;
    HiddenStateCaptureStats    capture_stats;
    size_t                     cp_handle_outputs_calls{0};
    std::vector<torch::Tensor> forward_hidden_states;
    std::vector<std::string>     capture_diagnostics;
    std::vector<int>             forward_capture_error_codes;
    std::vector<std::string>     forward_capture_error_messages;
    std::vector<bool>            capture_admissions;
    HiddenStateCaptureFatalState capture_fatal;
    bool serving_device_healthy{true};
    bool capture_plan_enabled{false};
    bool capture_plan_admission_ok{false};
    std::string capture_plan_admission_error;
    py::list                     all_hidden_layouts;
    py::list                     forward_logits;
    std::vector<int64_t>         forward_capture_inflight_samples;
    std::vector<int64_t>         forward_capture_inflight_bytes;
    int64_t                      capture_inflight_samples{0};
    int64_t                      capture_inflight_bytes{0};

    forward_hidden_states.reserve(forward_count);
    {
        const bool enable_cache_store =
            scenario_name != "prefill_only_pd_cache_store_disabled";
        PyWrappedModel model(params,
                             py_model,
                             /*is_prefill_cuda_graph_mode=*/false,
                             /*use_spec_decoding=*/false,
                             DSparkModelRole::NONE,
                             /*allow_cuda_graph=*/true,
                             /*track_cache_store_completion=*/false,
                             enable_cache_store);
        PyWrappedModelTestPeer::drainCapture(model);  // Deterministic test setup, never a serving barrier.
        capture_plan_enabled = PyWrappedModelTestPeer::capturePublisher(model) != nullptr;
        if (!capture_plan.is_none() && scenario.parallelism.tp_rank == 0) {
            auto admission = model.tryReserveHiddenStateCapture(999, 1);
            capture_plan_admission_ok = admission.ok();
            if (!admission.ok()) {
                capture_plan_admission_error = admission.status().ToString();
            }
        }
        if (!after_capture_setup.is_none()) {
            after_capture_setup(PyWrappedModelTestPeer::captureStore(model));
        }
        if (inspect_padding) {
            const auto padded = PyWrappedModelTestPeer::padInputs(model, scenario.inputs);
            py::dict   result;
            result["tokens"]                  = padded.combo_tokens;
            result["positions"]               = padded.combo_position_ids;
            result["hidden"]                  = padded.last_hidden_states;
            result["mask"]                    = padded.text_tokens_mask;
            result["input_lengths"]           = padded.input_lengths;
            result["prefix_lengths"]          = padded.prefix_lengths;
            result["sequence_lengths"]        = padded.sequence_lengths;
            result["sequence_lengths_plus_1"] = padded.sequence_lengths_plus_1;
            result["physical_table"]          = padded.kv_cache_block_id;
            result["kernel_table"]            = padded.kv_cache_kernel_block_id;
            result["output_indexes"]          = padded.lm_output_indexes;
            return result;
        }
        TestContextParallelProcessor* test_cp_processor = nullptr;
        if (scenario.replace_cp_processor) {
            auto processor = std::make_unique<TestContextParallelProcessor>(scenario.parallelism,
                                                               scenario.report_invalid_num_valid_tokens,
                                                               scenario.corrupt_restored_width,
                                                               py::hasattr(py_model, "position_aware_hidden"));
            test_cp_processor = processor.get();
            PyWrappedModelTestPeer::replaceContextParallelProcessor(model, std::move(processor));
        }
        for (size_t i = 0; i < forward_count; ++i) {
            auto forward_inputs = scenario.inputs;
            if (eplb_phase) {
                forward_inputs.is_target_verify = i > 0;
                forward_inputs.pd_separation    = false;
            }
            if (capture_only_first_forward && i > 0) {
                forward_inputs.capture_hidden_states = false;
            }
            if (scenario.replace_cp_processor) {
                // CP planning updates host input lengths in place; keep repeated test forwards isolated.
                forward_inputs.input_lengths = scenario.inputs.input_lengths.clone().pin_memory();
            }
            if (scenario.increment_request_ids_each_forward) {
                forward_inputs.request_id = scenario.inputs.request_id.clone().pin_memory();
                forward_inputs.request_id.add_(static_cast<int64_t>(i) * 1000);
            }
            std::vector<HiddenStateCaptureReservationPtr> reservations;
            bool                                          admitted = false;
            if (forward_inputs.capture_hidden_states && scenario.parallelism.tp_rank == 0
                && forward_inputs.request_id.defined() && forward_inputs.input_lengths.defined()) {
                const auto request_ids = forward_inputs.request_id.layout() == torch::kStrided ?
                                             forward_inputs.request_id.cpu().contiguous() :
                                             forward_inputs.request_id;
                const auto lengths     = forward_inputs.input_lengths.cpu().contiguous();
                // This direct-model harness supplies the synchronized capture
                // bit explicitly, including intentional bad/stale-admission
                // cases. Production gather sets it only after admission.
                admitted = request_ids.layout() == torch::kStrided && request_ids.numel() == lengths.numel()
                           && request_ids.numel() > 0;
                if (admitted) {
                    std::unordered_set<int64_t> seen;
                    for (int64_t request = 0; request < request_ids.numel(); ++request) {
                        const auto id = request_ids.data_ptr<int64_t>()[request];
                        if (id >= 0 && seen.insert(id).second) {
                            auto reservation =
                                model.tryReserveHiddenStateCapture(id, lengths.data_ptr<int32_t>()[request]);
                            admitted = reservation.ok() && admitted;
                            if (reservation.ok()) {
                                reservations.push_back(std::move(reservation.value()));
                            }
                        } else {
                            admitted = false;
                        }
                    }
                }
            }
            bool clone_fault_hit = false;
            std::optional<torch::Library> clone_fault;
            if (i == 0 && scenario.parallelism.tp_rank == 0 && !capture_plan.is_none()
                && capture_plan.cast<py::dict>().contains("inject_submit_oom")
                && capture_plan["inject_submit_oom"].cast<bool>()) {
                RTP_LLM_CHECK_WITH_INFO(admitted, "capture fault requires a live reservation");
                // Only trySubmit's clone of these IDs fails. Discard still sees the original, readable IDs.
                clone_fault.emplace(MAKE_TORCH_LIBRARY_IMPL(aten, TESTING_ONLY_GenericWrapper));
                clone_fault->impl("clone", [&](const at::Tensor&, std::optional<at::MemoryFormat>) -> at::Tensor {
                    clone_fault_hit = true;
                    C10_THROW_ERROR(OutOfMemoryError, "injected request-id clone allocation failure");
                });
                const auto& ids = forward_inputs.request_id;
                auto tagged = at::detail::make_tensor<c10::TensorImpl>(
                    c10::Storage(ids.storage()), ids.key_set().add(c10::DispatchKey::TESTING_ONLY_GenericWrapper), ids.dtype());
                tagged.unsafeGetTensorImpl()->set_sizes_contiguous(ids.sizes());
                forward_inputs.request_id = std::move(tagged);
            }
            if ((scenario_name == "capture_submit_fatal" || scenario_name == "capture_reject_fatal")
                && scenario.parallelism.tp_rank == 0) {
                RTP_LLM_CHECK_WITH_INFO(admitted, "capture fault requires a live reservation");
                // Valid metadata, but submit's clone or discard's data_ptr() throws a real c10::Error.
                forward_inputs.request_id = forward_inputs.request_id.clone();
                forward_inputs.request_id.unsafeGetTensorImpl()->release_storage_and_set_meta_custom_data_ptr_error_msg_(
                    scenario_name == "capture_submit_fatal" ? "injected capture request-id clone failure" :
                                                              "injected capture discard failure");
            }
            capture_admissions.push_back(admitted);
            if (cancel_capture_after_admission && forward_inputs.capture_hidden_states
                && scenario.parallelism.tp_rank == 0) {
                RTP_LLM_CHECK_WITH_INFO(admitted, "stale-admission scenario requires an actual reservation first");
                for (const auto& reservation : reservations) {
                    reservation->cancel();
                }
                // Preserve the already synchronized bit, as when cancellation
                // or publisher failure races a real admitted forward.
            }
            output = model.forward(forward_inputs);
            RTP_LLM_CHECK_WITH_INFO(!clone_fault || clone_fault_hit, "capture submit clone injection not reached");
            forward_capture_error_codes.push_back(static_cast<int>(output.hidden_state_capture_error.code()));
            forward_capture_error_messages.push_back(output.hidden_state_capture_error.ToString());
            if (!after_forward.is_none()) {
                after_forward(i);
            }
            PyWrappedModelTestPeer::drainCapture(model);
            capture_diagnostics.push_back(PyWrappedModelTestPeer::captureDiagnostic(model));
            capture_fatal = PyWrappedModelTestPeer::captureFatalState(model);
            forward_logits.append(output.logits.defined() ? py::cast(output.logits.detach().cpu()) : py::none());
            if (auto* publisher = PyWrappedModelTestPeer::capturePublisher(model)) {
                // Observe cancellation before the reservation tokens leave this iteration.
                forward_capture_inflight_samples.push_back(publisher->inflightSamples());
                forward_capture_inflight_bytes.push_back(publisher->inflightBytes());
            }
            if (output.all_hidden_states.defined()) {
                if (inspect_final_norm_parity) {
                    // Snapshot the device layout before .cpu() can densify a strided output.
                    py::dict layout;
                    layout["sizes"]          = output.all_hidden_states.sizes().vec();
                    layout["strides"]        = output.all_hidden_states.strides().vec();
                    layout["storage_offset"] = output.all_hidden_states.storage_offset();
                    layout["is_cuda"]        = output.all_hidden_states.is_cuda();
                    layout["is_contiguous"]  = output.all_hidden_states.is_contiguous();
                    layout["is_dense"]       = output.all_hidden_states.is_non_overlapping_and_dense();
                    all_hidden_layouts.append(std::move(layout));
                }
                forward_hidden_states.push_back(output.all_hidden_states.detach().cpu());
            } else {
                forward_hidden_states.emplace_back();
            }
        }
        if (scenario_name.find("cuda_lengths_host_prefix") == 0) {
            scenario.inputs.prefix_lengths = pinnedTensor({256, 128, 384}, {3});
            (void)model.forward(scenario.inputs);
            scenario.inputs.prefix_lengths = pinnedTensor({0, 0, 0}, {3});
            (void)model.forward(scenario.inputs);
        }
        PyWrappedModelTestPeer::closeCapture(model);
        const auto health = model.servingDeviceHealth();
        serving_device_healthy = !health || health->healthy();
        capture_stats = PyWrappedModelTestPeer::captureStats(model);
        capture_fatal = PyWrappedModelTestPeer::captureFatalState(model);
        if (auto* publisher = PyWrappedModelTestPeer::capturePublisher(model)) {
            capture_inflight_samples = publisher->inflightSamples();
            capture_inflight_bytes   = publisher->inflightBytes();
        }
        if (test_cp_processor != nullptr) {
            cp_handle_outputs_calls = test_cp_processor->handleOutputsCallCount();
        }
    }

    auto result                    = serializeResult(*cache_store, scenario.base_addresses, output);
    if (scenario_name == "capture_cuda_lengths") {
        result["source_input_lengths"] = scenario.inputs.input_lengths;
    }
    if (inspect_final_norm_parity) {
        result["all_hidden_layouts"] = std::move(all_hidden_layouts);
        result["selected_hidden_states"] =
            output.hidden_states.defined() ? py::cast(output.hidden_states.detach().cpu()) : py::none();
    }
    auto capture_metrics           = fake_metrics_reporter.snapshotHiddenStateCaptureMetrics();
    result["capture_metrics"]      = capture_metrics[0];
    result["capture_metric_types"] = capture_metrics[1];
    py::list serialized_forward_hidden_states;
    for (const auto& hidden_states : forward_hidden_states) {
        if (hidden_states.defined()) {
            serialized_forward_hidden_states.append(hidden_states);
        } else {
            serialized_forward_hidden_states.append(py::none());
        }
    }
    result["forward_hidden_states"]          = std::move(serialized_forward_hidden_states);
    result["forward_logits"] = std::move(forward_logits);
    result["forward_capture_error_codes"] = std::move(forward_capture_error_codes);
    result["forward_capture_error_messages"] = std::move(forward_capture_error_messages);
    result["forward_capture_inflight_samples"] = std::move(forward_capture_inflight_samples);
    result["forward_capture_inflight_bytes"] = std::move(forward_capture_inflight_bytes);

    result["capture_diagnostics"]            = std::move(capture_diagnostics);
    result["capture_admissions"]             = std::move(capture_admissions);
    result["capture_fatal"]                  = capture_fatal.failed;
    result["capture_fatal_message"]          = capture_fatal.message;
    result["serving_device_healthy"]         = serving_device_healthy;
    result["capture_plan_enabled"]           = capture_plan_enabled;
    result["capture_plan_admission_ok"]      = capture_plan_admission_ok;
    result["capture_plan_admission_error"]   = capture_plan_admission_error;
    result["capture_failure_count"]          = py::int_(capture_stats.failure_count);
    result["capture_broken_rejection_count"] = py::int_(capture_stats.broken_rejection_count);
    result["cp_handle_outputs_calls"]        = py::int_(cp_handle_outputs_calls);
    result["capture_inflight_samples"]       = capture_inflight_samples;
    result["capture_inflight_bytes"]         = capture_inflight_bytes;
    return result;
}

py::dict runDirtyGenerationPrefillCaptureScenario(py::object py_model) {
    static std::once_flag runtime_once;
    std::call_once(runtime_once, []() {
        initRuntime(/*device_id=*/0);
    });

    bool                          saw_dirty_capture_error = false;
    size_t                        available_before        = 0;
    size_t                        available_after         = 0;
    std::weak_ptr<KVCacheManager> manager_weak;
    {
        auto config  = makeCacheConfig({{"full", 4, 64}});
        auto layout  = makeLayout(config);
        auto manager = std::make_shared<KVCacheManager>(config,
                                                        /*warmup=*/true,
                                                        /*metrics_reporter=*/nullptr,
                                                        KVCacheConfig{},
                                                        ParallelismConfig{});
        RTP_LLM_CHECK_WITH_INFO(manager->init(), "dirty prefill capture test cache manager init failed");
        manager_weak     = manager;
        available_before = manager->availableBlocksNum();

        Weights weights;
        weights.layers.resize(1);
        GptModelDescription description;
        description.data_type                    = DataType::TYPE_BF16;
        description.norm_type                    = NormType::rmsnorm;
        description.attention_conf.head_num      = 1;
        description.attention_conf.kv_head_num   = 1;
        description.attention_conf.size_per_head = 4;

        HWKernelConfig hw_kernel_config;
        hw_kernel_config.enable_cuda_graph                          = true;
        hw_kernel_config.generation_prefill_cuda_graph_max_requests = 1;
        hw_kernel_config.generation_prefill_capture_token_buckets   = {4};
        hw_kernel_config.decode_capture_batch_sizes                 = {1};

        GptModelInitParams params{weights,
                                  description,
                                  layout.layout,
                                  /*model_id=*/0,
                                  ParallelismConfig{},
                                  hw_kernel_config,
                                  ProfilingDebugLoggingConfig{},
                                  RuntimeConfig{/*max_generate_batch_size=*/32},
                                  ConcurrencyConfig{},
                                  SpeculativeExecutionConfig{},
                                  /*max_seq_len=*/4,
                                  /*hidden_size=*/4,
                                  manager,
                                  /*mtp_cache_config_index=*/std::nullopt};
        params.kernel_block_table_width = 1;
        try {
            PyWrappedModel model(params, py_model);
        } catch (const DirtyCudaGraphCaptureError&) {
            saw_dirty_capture_error = true;
            available_after         = manager->availableBlocksNum();
        }
    }

    py::dict result;
    result["saw_dirty_capture_error"] = saw_dirty_capture_error;
    result["available_before"]        = available_before;
    result["available_after"]         = available_after;
    // A dirty graph runner remains process-local by design, but it no longer
    // owns an allocator request or the KVCacheManager itself.
    result["manager_retained"] = !manager_weak.expired();
    return result;
}

py::dict runGenerationPrefillCaptureScenario(py::object                                py_model,
                                             const std::string&                        expected_error_substring,
                                             const std::vector<std::pair<bool, bool>>& forward_flags,
                                             bool                                      release_gil_during_construction,
                                             bool                                      enable_eplb) {
    static std::once_flag runtime_once;
    std::call_once(runtime_once, []() {
        initRuntime(/*device_id=*/0);
    });

    auto config  = makeCacheConfig({{"full", 4, 64}});
    auto layout  = makeLayout(config);
    auto manager = std::make_shared<KVCacheManager>(config,
                                                    /*warmup=*/true,
                                                    /*metrics_reporter=*/nullptr,
                                                    KVCacheConfig{},
                                                    ParallelismConfig{});
    RTP_LLM_CHECK_WITH_INFO(manager->init(), "clean prefill capture test cache manager init failed");
    const size_t available_before = manager->availableBlocksNum();

    Weights weights;
    weights.layers.resize(forward_flags.empty() ? 1 : 2);
    if (!forward_flags.empty()) {
        auto lm_head    = std::make_shared<DenseWeights>();
        lm_head->kernel = torch::ones({2, 4}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
        weights.lm_head = std::move(lm_head);
    }
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_BF16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = 4;
    if (enable_eplb) {
        description.ffn_conf.moe_configs = MoeConfigs{2, 0, 1};
    }

    HWKernelConfig hw_kernel_config;
    hw_kernel_config.enable_cuda_graph                          = true;
    hw_kernel_config.generation_prefill_cuda_graph_max_requests = 1;
    hw_kernel_config.generation_prefill_capture_token_buckets   = {4};
    hw_kernel_config.decode_capture_batch_sizes                 = {1};

    GptModelInitParams params{weights,
                              description,
                              layout.layout,
                              /*model_id=*/0,
                              ParallelismConfig{},
                              hw_kernel_config,
                              ProfilingDebugLoggingConfig{},
                              RuntimeConfig{/*max_generate_batch_size=*/32},
                              ConcurrencyConfig{},
                              SpeculativeExecutionConfig{},
                              /*max_seq_len=*/4,
                              /*hidden_size=*/4,
                              manager,
                              /*mtp_cache_config_index=*/std::nullopt};
    params.kernel_block_table_width = 1;
    if (enable_eplb) {
        params.eplb_config.eplb_mode = EplbMode::STATS;
    }

    if (!forward_flags.empty()) {
        params.hidden_state_capture_layer_ids = {0, 1};
    }

    size_t      available_during  = 0;
    bool        graph_enabled     = false;
    bool        saw_capture_error = false;
    std::string capture_error_message;
    py::list    forwards;
    try {
        auto model_owner = [&]() {
            if (release_gil_during_construction) {
                py::gil_scoped_release release;
                return std::make_unique<PyWrappedModel>(params, py_model);
            }
            return std::make_unique<PyWrappedModel>(params, py_model);
        }();
        auto& model      = *model_owner;
        PyWrappedModelTestPeer::drainCapture(model);  // Test-only initialization barrier, not serving behavior.
        available_during = manager->availableBlocksNum();
        graph_enabled    = PyWrappedModelTestPeer::generationPrefillCudaGraphReady(model);
        for (size_t i = 0; i < forward_flags.size(); ++i) {
            // Reuse the captured FULL-group topology and reserved block 0; the
            // test model replaces attention math and never writes request KV.
            auto inputs = makeInputs(/*input_lengths=*/{3},
                                     /*request_ids=*/{801 + static_cast<int64_t>(i)},
                                     /*cache_keys=*/{0},
                                     /*cache_keys_width=*/1,
                                     /*block_ids=*/{0},
                                     /*group_tags=*/{"full"},
                                     /*block_table_width=*/1,
                                     config.group("full").seqSizePerBlock(),
                                     config.group("full").kvBlockStrideBytes());
            inputs.combo_tokens.add_(static_cast<int32_t>(i));
            inputs.combo_position_ids = pinnedTensor(i % 2 == 0 ? std::vector<int32_t>{0, 1, 2} :
                                                                 std::vector<int32_t>{2, 1, 0},
                                                      {3});
            inputs.pd_separation         = false;
            inputs.skip_lm_head          = forward_flags[i].first;
            inputs.capture_hidden_states = forward_flags[i].second;
            std::vector<HiddenStateCaptureReservationPtr> reservations;
            if (inputs.capture_hidden_states) {
                const auto request_ids = inputs.request_id.cpu().contiguous();
                const auto lengths     = inputs.input_lengths.cpu().contiguous();
                for (int64_t request = 0; request < request_ids.numel(); ++request) {
                    auto reservation = model.tryReserveHiddenStateCapture(request_ids.data_ptr<int64_t>()[request],
                                                                          lengths.data_ptr<int32_t>()[request]);
                    if (!reservation.ok()) {
                        inputs.capture_hidden_states = false;
                        break;
                    }
                    reservations.push_back(std::move(reservation.value()));
                }
            }
            const auto calls_before      = py_model.attr("forward_calls").cast<int64_t>();
            GptModelOutputs output;
            py::dict forward;
            model.prepareAttentionInputs(inputs);
            forward["prepared_after_prepare"] = PyWrappedModelTestPeer::attentionInputsPrepared(model);
            forward["attention_metadata_after_prepare"] = PyWrappedModelTestPeer::preparedAttentionMetadata(model);
            // Use a new table after fencing the prepare copy. A skipped refresh
            // must not pass through an aliased host tensor or an H2D race.
            inputs.kv_cache_kernel_block_id = pinnedTensor({static_cast<int32_t>(i + 1)}, {1, 1, 1});
            model.updateKVCacheKernelBlockId(inputs);
            forward["prepared_after_update"] = PyWrappedModelTestPeer::attentionInputsPrepared(model);
            forward["attention_metadata"] = PyWrappedModelTestPeer::preparedAttentionMetadata(model);
            output = model.forward(inputs);
            forward["prepared_after_forward"] = PyWrappedModelTestPeer::attentionInputsPrepared(model);
            PyWrappedModelTestPeer::drainCapture(model);
            forward["python_forward_calls"] = py_model.attr("forward_calls").cast<int64_t>() - calls_before;
            forward["replayed"] =
                output.generation_prefill_cuda_graph_status == GenerationPrefillCudaGraphStatus::REPLAYED;
            forward["not_requested"] =
                output.generation_prefill_cuda_graph_status == GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
            forward["logits"] = output.logits.defined() ? py::cast(output.logits.cpu()) : py::none();
            // Retain the main output across subsequent replays to catch loss
            // of the wrapper clone. Auxiliary graph output is a per-replay view.
            forward["hidden_states"]            = output.all_hidden_states;
            forward["mtp_target_hidden_states"] = output.mtp_target_hidden_states.cpu();
            forwards.append(std::move(forward));
            model.releaseBuffers();
        }
    } catch (const std::exception& e) {
        // Failure scenarios name the exact injected stage they expect. Any
        // other constructor exception must escape and fail the Python test
        // instead of being reduced to a generic boolean and producing a false
        // green cleanup result. The success scenario passes an empty string and
        // therefore accepts no exception at all.
        if (expected_error_substring.empty()
            || std::string(e.what()).find(expected_error_substring) == std::string::npos) {
            throw;
        }
        saw_capture_error     = true;
        capture_error_message = e.what();
        available_during      = manager->availableBlocksNum();
    }

    py::dict result;
    result["graph_enabled"]         = graph_enabled;
    result["saw_capture_error"]     = saw_capture_error;
    result["capture_error_message"] = capture_error_message;
    result["available_before"]      = available_before;
    result["available_during"]      = available_during;
    result["available_after"]       = manager->availableBlocksNum();
    result["forwards"]              = std::move(forwards);
    return result;
}

// Exercise input preparation, Python forward, graphs and custom output together.
// Only decoder math is replaced; all routing and post-layers code is production.
py::dict
runCustomOutput(py::object py_model, py::object handler, torch::Tensor indexes, bool python_norm, bool compact_output) {
    ensureRuntimeInitialized();
    constexpr int     width             = 4;
    constexpr int64_t block_table_width = 2;
    const bool        enable_graph      = python_norm;
    Weights           weights;
    weights.layers.resize(1);
    auto lm_head            = std::make_shared<DenseWeights>();
    lm_head->kernel         = torch::eye(width, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16));
    weights.lm_head         = lm_head;
    auto norm               = std::make_shared<LayerNormWeights>();
    norm->gamma             = torch::ones({width}, lm_head->kernel.options());
    weights.final_layernorm = norm;
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_BF16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = width;
    auto               layout = std::make_optional(makeLayout(makeCacheConfig({{"full", 4, 64}})).layout);
    GptModelInitParams params{weights, description, layout};
    // Keep the decode graph capture bound in sync with the default
    // concurrency limit; the aggregate default of 1 would cap capture buckets.
    params.runtime_config.max_generate_batch_size = 32;
    if (enable_graph) {
        params.cache_manager = std::make_shared<KVCacheManager>(makeCacheConfig({{"full", 4, 64}}),
                                                                /*warmup=*/true,
                                                                /*metrics_reporter=*/nullptr,
                                                                KVCacheConfig{},
                                                                ParallelismConfig{});
        TORCH_CHECK(params.cache_manager->init(), "custom output test cache manager init failed");
        params.max_seq_len                                                 = 8;
        params.hidden_size                                                 = width;
        params.kernel_block_table_width                                    = block_table_width;
        params.hw_kernel_config.enable_cuda_graph                          = true;
        params.hw_kernel_config.generation_prefill_cuda_graph_max_requests = 2;
        params.hw_kernel_config.generation_prefill_capture_token_buckets   = {8};
        params.hw_kernel_config.decode_capture_batch_sizes                 = {1, 2};
        params.runtime_config.fifo_scheduler_config.max_context_batch_size = 2;
    }
    if (!handler.is_none()) {
        py_model.attr("custom_output_handler") = std::move(handler);
    }
    PyWrappedModel model(params, std::move(py_model));

    auto inputs         = makeInputs({3, 3}, {1, 2}, {1, 2, 3, 4}, 2, {1, 2, 3, 4}, {"full"}, block_table_width, 4, 64);
    inputs.combo_tokens = torch::arange(6, torch::kInt32).pin_memory();
    inputs.pd_separation            = false;
    inputs.kv_cache_block_id        = inputs.kv_cache_block_id.squeeze(0);
    inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.squeeze(0);
    inputs.custom_output_indexes    = std::move(indexes);
    inputs.need_all_logits          = !python_norm;
    py::dict result;
    if (enable_graph) {
        model.prepareAttentionInputs(inputs);
        model.updateKVCacheKernelBlockId(inputs);
    }
    const auto outputs            = compact_output ? PyWrappedModelTestPeer::forwardPostLayersLastHidden(
                                              model, torch::ones({2, width}, lm_head->kernel.options()), inputs) :
                                                     model.forward(inputs);
    result["graph_status"]  = generationPrefillCudaGraphStatusString(outputs.generation_prefill_cuda_graph_status);
    result["custom_output"] = outputs.custom_output;
    result["custom_output_error"] = outputs.custom_output_error;
    result["logits"]              = outputs.logits;
    if (enable_graph) {
        auto       decode              = inputs;
        const auto batch               = inputs.input_lengths.size(0);
        decode.combo_tokens            = torch::arange(batch, torch::kInt32).pin_memory();
        decode.sequence_lengths        = inputs.input_lengths;
        decode.prefix_lengths          = torch::empty({0}, torch::kInt32).pin_memory();
        decode.lm_output_indexes       = torch::arange(batch, torch::kInt32).pin_memory();
        decode.custom_output_indexes   = torch::Tensor();
        result["decode_custom_output"] = model.forward(decode).custom_output;
        // Same graph shape, different tokens and scoring positions: no stale replay data.
        inputs.combo_tokens          = inputs.combo_tokens.flip({0}).pin_memory();
        inputs.custom_output_indexes = (inputs.custom_output_indexes - 1).pin_memory();
        model.prepareAttentionInputs(inputs);
        model.updateKVCacheKernelBlockId(inputs);
        auto next                    = model.forward(inputs);
        result["next_custom_output"] = next.custom_output;
        result["next_logits"]        = next.logits;
    }
    return result;
}

std::unique_ptr<Weights> convertNativeLmHead(torch::Tensor kernel, torch::Tensor scales, bool mixed_quantization) {
    auto globals = std::make_unique<TensorMap>();
    globals->emplace(W::lm_head, std::move(kernel));
    if (scales.defined()) {
        globals->emplace(W::lm_head_s, std::move(scales));
    }
    QuantAlgo quantization;
    if (mixed_quantization) {
        quantization.setQuantAlgo("modelopt_fp4", 4, 16);
    }
    return WeightsConverter(false, quantization).createGptWeights(std::make_unique<TensorMaps>(1), std::move(globals));
}

py::object makeNativeLmHead(py::object                   py_model,
                            torch::Tensor                kernel,
                            std::optional<torch::Tensor> scales,
                            int                          tp_size,
                            int                          tp_rank,
                            size_t                       vocab_size,
                            std::optional<torch::Tensor> proposal_buffer) {
    if (!isRuntimeInitialized()) {
        initRuntime(kernel.get_device());
    }
    auto                weights = convertNativeLmHead(kernel, scales.value_or(torch::Tensor()), true);
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_BF16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = kernel.size(1);
    description.output_vocab_size            = vocab_size;
    description.output_vocab_padded_size     = kernel.size(0) * tp_size;
    GptModelInitParams params{*weights, description, std::nullopt};
    params.runtime_config.max_generate_batch_size = 32;
    params.parallelism_config.tp_size    = tp_size;
    params.parallelism_config.tp_rank    = tp_rank;
    params.parallelism_config.local_rank = kernel.get_device();
    auto model                           = std::make_shared<PyWrappedModel>(params, std::move(py_model));
    if (proposal_buffer) {
        PyWrappedModelTestPeer::setProposalLogitsBuffer(*model, *proposal_buffer);
    }
    return py::cpp_function(
        [model](const torch::Tensor& hidden, const torch::Tensor& indexes, bool compact, bool need_all_logits) {
            auto outputs = PyWrappedModelTestPeer::nativePostLayers(*model, hidden, indexes, compact, need_all_logits);
            py::dict result;
            result["logits"]        = outputs.logits;
            result["all_logits"]    = outputs.all_logits;
            result["hidden_states"] = outputs.hidden_states;
            return result;
        },
        py::arg("hidden"),
        py::arg("indexes"),
        py::arg("compact")         = false,
        py::arg("need_all_logits") = false);
}

py::dict runMtpDecodeForward(py::object py_model, const std::string& scenario) {
    static std::once_flag runtime_once;
    std::call_once(runtime_once, []() { initRuntime(/*device_id=*/0); });
    constexpr int                  width          = 4;
    const bool                     inline_prepare = scenario == "sp_unaligned_inline_prepare";
    const bool                     tagged_q1      = scenario == "multi_tag_q1_prepare";
    const bool                     sp_unaligned   = scenario == "sp_unaligned" || inline_prepare || tagged_q1;
    const std::vector<std::string> tags =
        tagged_q1 ? std::vector<std::string>{"full", "aux"} : std::vector<std::string>{"full"};
    auto    config = makeCacheConfig(tagged_q1 ? std::vector<GroupSpec>{{"full", 4, 64}, {"aux", 4, 64}} :
                                              std::vector<GroupSpec>{{"full", 4, 64}});
    Weights weights;
    weights.layers.resize(1);
    auto lm_head    = std::make_shared<DenseWeights>();
    lm_head->kernel = torch::eye(width, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16));
    weights.lm_head = std::move(lm_head);
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_BF16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = width;
    description.output_vocab_size            = width;
    description.output_vocab_padded_size     = width;
    if (sp_unaligned) {
        weights.lm_head.reset();
    }
    GptModelInitParams params{weights, description, std::make_optional(makeLayout(config).layout)};
    if (sp_unaligned) {
        // Exercise TP2 padding geometry on one GPU. No decoder or post-layer
        // collective is mocked: the fake decoder has no collectives, and this
        // scenario omits lm_head rather than pretending to test TP transport.
        params.parallelism_config.tp_size = 2;
        // world_size describes real test participants, unlike the synthetic
        // TP2 padding geometry. Do not request a distributed capture barrier.
        params.parallelism_config.world_size = 1;
    }
    params.cache_manager =
        std::make_shared<KVCacheManager>(config, true, nullptr, KVCacheConfig{}, ParallelismConfig{});
    TORCH_CHECK(params.cache_manager->init(), "decode forward test cache manager init failed");
    params.max_seq_len                        = 8;
    params.hidden_size                        = width;
    params.kernel_block_table_width           = 2;
    params.hw_kernel_config.enable_cuda_graph = true;
    if (!sp_unaligned) {
        params.hw_kernel_config.generation_prefill_cuda_graph_max_requests = 2;
        params.hw_kernel_config.generation_prefill_capture_token_buckets   = {8};
    }
    params.hw_kernel_config.decode_capture_batch_sizes                 = {1, 2};
    params.runtime_config.max_generate_batch_size                      = 2;
    params.runtime_config.fifo_scheduler_config.max_context_batch_size = 2;
    params.profile_debug_logging_config.check_nan                      = scenario == "check_nan";
    PyWrappedModel model(params, py_model);

    const bool context = scenario == "context";
    auto       inputs =
        makeInputs(context ? std::vector<int32_t>{3, 3} : std::vector<int32_t>{1, 1},
                   {1, 2},
                   {1, 2, 3, 4},
                   2,
                   tagged_q1 ? std::vector<int32_t>{1, 2, 3, 4, 4, 3, 2, 1} : std::vector<int32_t>{1, 2, 3, 4},
                   tags,
                   2,
                   4,
                   64);
    inputs.pd_separation = false;
    if (!tagged_q1) {
        inputs.kv_cache_block_id        = inputs.kv_cache_block_id.squeeze(0);
        inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.squeeze(0);
    }
    inputs.combo_tokens = torch::arange(
        1, inputs.combo_tokens.numel() + 1, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    if (!context) {
        inputs.sequence_lengths = pinnedTensor({3, 4}, {2});
        inputs.prefix_lengths   = pinnedTensor({}, {0});
    }
    inputs.need_all_logits = scenario == "all_logits";
    if (sp_unaligned) {
        // Prime the same physical B=2 graph with nonzero data in both rows.
        // The later B=1 replay must actively zero the old second row.
        inputs.combo_tokens = inputs.combo_tokens + 6;
        inputs.last_hidden_states =
            torch::full({2, width}, 7, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
        model.prepareAttentionInputs(inputs);
        model.updateKVCacheKernelBlockId(inputs);
        (void)model.forward(inputs);
        inputs               = makeInputs({1},
                                          {1},
                                          {1, 2},
                            2,
                            tagged_q1 ? std::vector<int32_t>{1, 2, 3, 4} : std::vector<int32_t>{1, 2},
                            tags,
                            2,
                            4,
                            64);
        inputs.pd_separation = false;
        if (!tagged_q1) {
            inputs.kv_cache_block_id        = inputs.kv_cache_block_id.squeeze(0);
            inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.squeeze(0);
        }
        inputs.combo_tokens = torch::ones({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        inputs.last_hidden_states =
            torch::arange(10, 10 + width, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA))
                .reshape({1, width});
        inputs.sequence_lengths = pinnedTensor({3}, {1});
        inputs.prefix_lengths   = pinnedTensor({}, {0});
    }
    if (tagged_q1) {
        inputs.input_lengths            = inputs.input_lengths.cuda();
        inputs.sequence_lengths         = inputs.sequence_lengths.cuda();
        inputs.kv_cache_block_id        = inputs.kv_cache_block_id.cuda();
        inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.cuda();
    }
    py::dict result;
    result["first_input_hiddens"] = inputs.last_hidden_states;
    result["python_calls_before"] = py_model.attr("forward_calls");
    if (!inline_prepare) {
        model.prepareAttentionInputs(inputs);
        if (tagged_q1) {
            result["first_tag_metadata"] = PyWrappedModelTestPeer::preparedTagMetadata(model);
        }
        model.updateKVCacheKernelBlockId(inputs);
    }
    auto first                         = model.forward(inputs);
    result["python_calls_after_first"] = py_model.attr("forward_calls");
    result["first_normalized"]         = first.all_hidden_states;
    result["first_recurrent"]          = first.mtp_target_hidden_states;
    result["first_logits"]             = first.logits;

    // Change source addresses and values before replaying the same graph key.
    inputs.combo_tokens = inputs.combo_tokens + 3;
    if (sp_unaligned) {
        inputs.last_hidden_states = inputs.last_hidden_states + 5;
    }
    if (tagged_q1) {
        inputs.sequence_lengths            = inputs.sequence_lengths + 3;
        py_model.attr("fail_next_prepare") = true;
        try {
            model.prepareAttentionInputs(inputs);
            TORCH_CHECK(false, "injected Q1 prepare failure was not propagated");
        } catch (const py::error_already_set& e) {
            TORCH_CHECK(std::string(e.what()).find("injected Q1 prepare failure") != std::string::npos, e.what());
        }
        result["published_after_failure"] = PyWrappedModelTestPeer::attentionInputsPrepared(model);
    }
    result["next_input_hiddens"] = inputs.last_hidden_states;
    if (!inline_prepare) {
        model.prepareAttentionInputs(inputs);
        if (tagged_q1) {
            result["next_tag_metadata"] = PyWrappedModelTestPeer::preparedTagMetadata(model);
        }
        model.updateKVCacheKernelBlockId(inputs);
    }
    auto next                           = model.forward(inputs);
    result["python_calls_after_second"] = py_model.attr("forward_calls");
    result["next_normalized"]           = next.all_hidden_states;
    result["next_recurrent"]            = next.mtp_target_hidden_states;
    result["next_logits"]               = next.logits;
    result["normal_snapshots_distinct"] = first.all_hidden_states.data_ptr() != next.all_hidden_states.data_ptr();
    result["recurrent_snapshots_distinct"] =
        first.mtp_target_hidden_states.data_ptr() != next.mtp_target_hidden_states.data_ptr();
    if (tagged_q1) {
        // B=3 pads to physical B=4, exceeding the largest captured bucket B=2.
        // Prepare retains raw source rows; forward materializes the eager layout.
        auto fallback                     = inputs;
        fallback.combo_tokens             = inputs.combo_tokens.repeat({3});
        fallback.last_hidden_states       = inputs.last_hidden_states.repeat({3, 1});
        fallback.input_lengths            = inputs.input_lengths.repeat({3});
        fallback.sequence_lengths         = inputs.sequence_lengths.repeat({3});
        fallback.kv_cache_block_id        = inputs.kv_cache_block_id.repeat({1, 3, 1});
        fallback.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.repeat({1, 3, 1});
        model.prepareAttentionInputs(fallback);
        result["fallback_normalized"]   = model.forward(fallback).all_hidden_states;
        result["fallback_tag_metadata"] = PyWrappedModelTestPeer::preparedTagMetadata(model, true);
    }
    return result;
}

py::dict runPPWarmUpInputTensorsScenario(py::object           py_model,
                                         int64_t              tp_size,
                                         std::vector<int32_t> input_lengths,
                                         bool                 is_decode,
                                         bool                 is_target_verify,
                                         bool                 is_draft_extend,
                                         bool                 enable_cp) {
    ensureRuntimeInitialized();
    auto              config = makeCacheConfig({{"default", 2, 16}});
    auto              layout = makeLayout(config);
    ParallelismConfig parallelism;
    parallelism.tp_size = tp_size;
    parallelism.tp_rank = 0;
    parallelism.pp_size = 2;
    parallelism.pp_rank = 1;
    if (enable_cp) {
        parallelism.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    }
    auto    manager = std::make_shared<KVCacheManager>(config,
                                                    /*warmup=*/true,
                                                    /*metrics_reporter=*/nullptr,
                                                    KVCacheConfig{},
                                                    parallelism);
    Weights weights;
    weights.layers.resize(1);
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_FP16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = 4;

    GptModelInitParams params{weights,
                              description,
                              std::make_optional(layout.layout),
                              /*model_id=*/0,
                              parallelism,
                              HWKernelConfig{},
                              ProfilingDebugLoggingConfig{},
                              RuntimeConfig{/*max_generate_batch_size=*/32},
                              ConcurrencyConfig{},
                              SpeculativeExecutionConfig{},
                              /*max_seq_len=*/64,
                              /*hidden_size=*/4,
                              manager,
                              /*mtp_cache_config_index=*/0,
                              /*hc_mult=*/1};
    PyWrappedModel     model(params,
                         std::move(py_model),
                         /*is_prefill_cuda_graph_mode=*/false,
                         /*use_spec_decoding=*/false,
                         DSparkModelRole::NONE,
                         /*allow_cuda_graph=*/false,
                         /*track_cache_store_completion=*/false,
                         /*enable_cache_store=*/false);

    int64_t total_tokens = 0;
    for (int32_t len : input_lengths) {
        total_tokens += len;
    }
    const auto     host = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    GptModelInputs inputs;
    inputs.combo_tokens  = torch::arange(total_tokens, host);
    inputs.input_lengths = pinnedTensor(input_lengths, {static_cast<int64_t>(input_lengths.size())});
    inputs.sequence_lengths =
        is_decode ? torch::full({static_cast<int64_t>(input_lengths.size())}, 4, host) : torch::empty({0}, host);
    inputs.is_target_verify = is_target_verify;
    inputs.is_draft_extend  = is_draft_extend;

    auto     intermediates = model.makePPWarmUpInputTensors(inputs, enable_cp);
    py::dict result;
    result["pp_intermediates"] = intermediates.tensors;
    return result;
}

}  // namespace
}  // namespace rtp_llm::test

PYBIND11_MODULE(libth_pywrapped_model_cache_store_integration_test, m) {
    // Serving status is process-wide. Keep it active across worker reports and
    // borrowed reporter snapshots, including standalone Python-owned publishers.
    rtp_llm::startKmonServiceStatus(nullptr);
    rtp_llm::setKmonServiceServing(true);
    m.add_object("_kmon_service_status", py::capsule(&rtp_llm::stopKmonServiceStatus));
    torch_ext::registerPyOpDefs(m);
    rtp_llm::registerExecCtxOps(m);
    py::class_<rtp_llm::test::AttentionInputBuilder>(m, "AttentionInputBuilder")
        .def(py::init<py::object>())
        .def("build", &rtp_llm::test::AttentionInputBuilder::build)
        .def("build_cache_store_inputs", &rtp_llm::test::AttentionInputBuilder::buildCacheStoreInputs);

    m.def("make_native_lm_head",
          &rtp_llm::test::makeNativeLmHead,
          py::arg("py_model"),
          py::arg("kernel"),
          py::arg("scales")          = torch::Tensor(),
          py::arg("tp_size")         = 1,
          py::arg("tp_rank")         = 0,
          py::arg("vocab_size")      = 0,
          py::arg("proposal_buffer") = py::none());
    m.def(
        "convert_native_lm_head",
        [](torch::Tensor kernel, std::optional<torch::Tensor> scales, bool mixed_quantization) {
            auto weights = rtp_llm::test::convertNativeLmHead(
                std::move(kernel), scales.value_or(torch::Tensor()), mixed_quantization);
            return py::make_tuple(weights->lm_head->kernel, weights->lm_head->scales);
        },
        py::arg("kernel"),
        py::arg("scales")             = torch::Tensor(),
        py::arg("mixed_quantization") = true);
    m.def("run_post_layers",
          &rtp_llm::test::runCustomOutput,
          py::arg("py_model"),
          py::arg("handler"),
          py::arg("indexes"),
          py::arg("python_norm"),
          py::arg("compact_output") = false);
    using Publisher   = rtp_llm::HiddenStateCapturePublisher;
    using Reservation = rtp_llm::HiddenStateCaptureReservation;
    using Peer        = rtp_llm::test::PyWrappedModelTestPeer;
    py::class_<Reservation, rtp_llm::HiddenStateCaptureReservationPtr>(m, "CaptureReservation")
        .def("cancel", &Reservation::cancel, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("active", &Reservation::active);
    using Admission = rtp_llm::HiddenStateCaptureAdmissionResult;
    py::class_<Admission>(m, "CaptureAdmission")
        .def_property_readonly("ok", &Admission::ok)
        .def_property_readonly("code", [](const Admission& result) { return static_cast<int>(result.status().code()); })
        .def_property_readonly("message", [](const Admission& result) { return result.status().ToString(); })
        .def_property_readonly("reservation", [](const Admission& result) { return result.value(); });
    py::class_<Publisher>(m, "CapturePublisher")
        .def(py::init([](int64_t            samples,
                         int64_t            bytes,
                         int64_t            tokens,
                         int64_t            batches,
                         const std::string& model_dtype,
                         bool                       fp8,
                         const std::vector<int64_t>& layer_ids,
                         int64_t                    poll_interval_ms) {
                 rtp_llm::HiddenStateCaptureLimits limits{samples, bytes, tokens, batches, poll_interval_ms};
                 auto                              dtype = torch::kFloat16;
                 if (model_dtype == "bfloat16")
                     dtype = torch::kBFloat16;
                 else if (model_dtype == "float32")
                     dtype = torch::kFloat32;
                 else if (model_dtype == "float64")
                     dtype = torch::kFloat64;
                 else if (model_dtype != "float16")
                     throw std::invalid_argument("unsupported test model dtype");
                 return std::make_unique<Publisher>(2,
                                                    1,
                                                    fp8 ? rtp_llm::HiddenStateCaptureDtype::FP8_E4M3 :
                                                          rtp_llm::HiddenStateCaptureDtype::BF16,
                                                    dtype,
                                                    true,
                                                    0,
                                                    std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{}),
                                                    limits,
                                                    layer_ids);
             }),
             py::arg("samples")     = 64,
             py::arg("bytes")       = 1073741824,
             py::arg("tokens")      = 131072,
             py::arg("batches")     = 8,
             py::arg("model_dtype") = "float16",
             py::arg("fp8")         = false,
             py::arg("layer_ids")        = std::vector<int64_t>{0, 1},
             py::arg("poll_interval_ms") = 1000)
        .def("metrics", [](Publisher& publisher) {
            return rtp_llm::test::FakeMetricsReporter(Peer::captureMetricsReporter(publisher))
                .snapshotHiddenStateCaptureMetrics();
        })
        .def("poll", &Peer::pollCapture)
        .def("poll_with_key_copy_failure", &Peer::pollWithKeyCopyFailure)
        .def("reservation_generation", &Peer::reservationGeneration)
        .def("reserve", &Publisher::tryReserve)
        .def("submit", &Publisher::trySubmit)
        .def(
            "drain",
            [](Publisher& publisher, int64_t timeout_ms) {
                if (timeout_ms < 0) {
                    throw std::invalid_argument("capture drain timeout must be nonnegative");
                }
                return Peer::waitCaptureDrain(publisher, std::chrono::milliseconds(timeout_ms));
            },
            py::arg("timeout_ms") = 10000)
        .def("wait_stopping",
             [](Publisher& publisher) { return Peer::waitCaptureStopping(publisher, std::chrono::seconds(10)); })
        .def("close", &Publisher::flushAndClose)
        .def_property_readonly("inflight_samples", &Publisher::inflightSamples)
        .def_property_readonly("inflight_bytes", &Publisher::inflightBytes)
        .def_property_readonly("diagnostic", &Publisher::diagnostic)
        .def_property_readonly("fatal", [](const Publisher& publisher) { return publisher.fatalState().failed; });
    py::class_<rtp_llm::test::CaptureAtenProbe>(m, "CaptureAtenProbe")
        .def(py::init<>())
        .def("wait", &rtp_llm::test::CaptureAtenProbe::wait, py::arg("timeout_ms") = 10000)
        .def("resume", &rtp_llm::test::CaptureAtenProbe::resume)
        .def("close", &rtp_llm::test::CaptureAtenProbe::close);
    m.def("capture_gil_held", [] { return PyGILState_Check() != 0; });
    m.def("drain_capture_publisher_without_close", &rtp_llm::test::drainCapturePublisherWithoutClose);
    m.def("run_tp_sync_cache_rows", &rtp_llm::test::runTpSyncCacheRows);
    m.def("close_capture_publisher_without_gil", &rtp_llm::test::closeCapturePublisherWithoutGil);
    m.def("initialize_capture_publisher", &rtp_llm::test::initializeCapturePublisher);
    m.def("run_tp_sync_model_inputs_scenario",
          &rtp_llm::test::runTpSyncModelInputsScenario,
          py::arg("tp_rank"),
          py::arg("tp_size"),
          py::arg("flags"),
          py::arg("skip_run"),
          py::arg("initial_flags") = false,
          py::arg("grouped_cache") = false);
    m.def("run_mtp_decode_forward", &rtp_llm::test::runMtpDecodeForward);
    m.def("run_scenario",
          &rtp_llm::test::runPyWrappedModelCacheStoreScenario,
          py::arg("py_model"),
          py::arg("scenario_name"),
          py::arg("forward_count")                  = 1,
          py::arg("capture_only_first_forward")     = false,
          py::arg("after_forward")                  = py::none(),
          py::arg("cancel_capture_after_admission") = false,
          py::arg("after_capture_setup")            = py::none(),
          py::arg("owns_py_model")                  = true,
          py::arg("capture_plan")                   = py::none());
    m.def("run_dirty_generation_prefill_capture_scenario",
          &rtp_llm::test::runDirtyGenerationPrefillCaptureScenario,
          py::arg("py_model"));
    m.def("run_generation_prefill_capture_scenario",
          &rtp_llm::test::runGenerationPrefillCaptureScenario,
          py::arg("py_model"),
          py::arg("expected_error_substring")        = "",
          py::arg("forward_flags")                   = std::vector<std::pair<bool, bool>>{},
          py::arg("release_gil_during_construction") = false,
          py::arg("enable_eplb")                     = false);
    m.def("run_pp_warmup_input_tensors",
          &rtp_llm::test::runPPWarmUpInputTensorsScenario,
          py::arg("py_model"),
          py::arg("tp_size"),
          py::arg("input_lengths"),
          py::arg("is_decode")        = false,
          py::arg("is_target_verify") = false,
          py::arg("is_draft_extend")  = false,
          py::arg("enable_cp")        = false);
}
