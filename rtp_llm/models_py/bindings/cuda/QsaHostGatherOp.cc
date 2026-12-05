#include "rtp_llm/models_py/bindings/cuda/QsaHostGatherOp.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <array>
#include <limits>
#include <tuple>

#include "rtp_llm/models_py/bindings/cuda/kernels/qsa_host_gather.h"

namespace rtp_llm {
namespace py = pybind11;
namespace {

using namespace qsa;

constexpr int32_t kSmemHashMax = 4096;

void checkTensor(const at::Tensor& tensor, c10::Device device, at::ScalarType type, at::IntArrayRef shape) {
    TORCH_CHECK(tensor.defined() && tensor.device() == device && tensor.scalar_type() == type
                    && tensor.is_contiguous() && tensor.sizes().equals(shape),
                "QSA Host gather input has inconsistent shape, stride, device or type");
}

size_t bytesFromTensorAddress(const at::Tensor& tensor) {
    const auto bytes  = tensor.storage().nbytes();
    const auto offset = static_cast<size_t>(tensor.storage_offset());
    TORCH_CHECK(offset <= bytes / tensor.element_size(), "QSA Host gather tensor offset is outside its storage");
    return bytes - offset * tensor.element_size();
}

int32_t nextPowerOfTwo(int64_t n) {
    int64_t p = 64;
    while (p < n && p < (int64_t{1} << 28)) {
        p <<= 1;
    }
    return static_cast<int32_t>(p);
}

using ExternalHotCache = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

class QsaHostGatherWorkspace {
public:
    QsaHostGatherWorkspace(int32_t batch,
                           int32_t columns,
                           int32_t queries,
                           int32_t selected_width,
                           int32_t page_tokens,
                           int32_t atom_tokens,
                           int32_t hot_pages,
                           c10::Device device):
        batch_(batch),
        columns_(columns),
        queries_(queries),
        width_(selected_width),
        page_tokens_(page_tokens),
        atom_tokens_(atom_tokens),
        hot_pages_(hot_pages),
        device_(device) {
        constexpr auto max_i32 = std::numeric_limits<int32_t>::max();
        TORCH_CHECK(device.is_cuda() && device.has_index() && batch > 0 && columns > 0 && queries > 0
                        && selected_width > 0 && queries <= max_i32 / selected_width && page_tokens > 0
                        && atom_tokens > 0 && page_tokens % atom_tokens == 0 && columns <= max_i32 / page_tokens
                        && hot_pages > 0 && hot_pages <= 32767 / (page_tokens / atom_tokens),
                    "Invalid QSA Host gather workspace geometry");
        atoms_per_row_ = hot_pages * (page_tokens / atom_tokens);
        const int64_t logical_atoms = int64_t{columns} * (page_tokens / atom_tokens);
        const int64_t max_step_atoms = std::min(int64_t{queries} * selected_width, logical_atoms);
        // Keep open-addressing load factor <= 75% (for Qwen4 decode width=2051,
        // (2051 * 4 + 2) / 3 = 2735 -> 4096 == kSmemHashMax, 50.07% load, 32 KiB SMEM).
        hash_capacity_ = nextPowerOfTwo((max_step_atoms * 4 + 2) / 3);

        const auto bytes  = at::TensorOptions().device(device).dtype(at::kByte);
        const auto ints   = at::TensorOptions().device(device).dtype(at::kInt);
        const auto shorts = at::TensorOptions().device(device).dtype(at::kShort);
        const auto longs  = at::TensorOptions().device(device).dtype(at::kLong);

        rows_              = at::empty({batch, sizeof(HostGatherRow)}, bytes);
        atoms_             = at::empty({batch, atoms_per_row_, sizeof(HostGatherAtom)}, bytes);
        locators_          = at::empty({batch, queries, selected_width}, ints);
        status_            = at::empty({batch}, bytes);
        unique_host_atoms_ = at::empty({batch, atoms_per_row_}, ints);
        lru_scratch_       = at::empty({batch, atoms_per_row_}, shorts);
        slot_flags_        = at::empty({batch, atoms_per_row_}, bytes);
        if (hash_capacity_ > kSmemHashMax) {
            hash_keys_ = at::empty({batch, hash_capacity_}, ints);
            hash_vals_ = at::empty({batch, hash_capacity_}, ints);
        }

        // Default internal persistent hot-cache state (used when caller does not
        // supply external per-layer hot-cache tensors).
        slot_addr_         = at::zeros({batch, atoms_per_row_}, longs);
        slot_generation_   = at::zeros({batch, atoms_per_row_}, longs);
        slot_atom_in_page_ = at::full({batch, atoms_per_row_}, -1, ints);
        slot_logical_atom_ = at::full({batch, atoms_per_row_}, -1, ints);
        lru_slots_ =
            at::arange(atoms_per_row_, shorts).unsqueeze(0).expand({batch, atoms_per_row_}).contiguous();
        counters_ = at::zeros({kHostGatherCounterCount}, longs);
    }

    void resetHotCache() {
        slot_addr_.zero_();
        slot_generation_.zero_();
        slot_atom_in_page_.fill_(-1);
        slot_logical_atom_.fill_(-1);
        lru_slots_.copy_(
            at::arange(atoms_per_row_, lru_slots_.options()).unsqueeze(0).expand({batch_, atoms_per_row_}));
    }

    void resetCounters() {
        counters_.zero_();
    }

    std::array<uint64_t, kHostGatherCounterCount> readCounters() const {
        auto cpu = counters_.to(at::kCPU, at::kLong, /*non_blocking=*/false).contiguous();
        const auto* data = reinterpret_cast<const uint64_t*>(cpu.const_data_ptr<int64_t>());
        return {data[0], data[1], data[2], data[3]};
    }

    void resolve(const at::Tensor& selected,
                 const at::Tensor& visible,
                 const at::Tensor& rows,
                 const at::Tensor& expected_generations,
                 const at::Tensor& pages,
                 const at::Tensor& device_table,
                 const at::Tensor& hot_pages,
                 const at::Tensor& kv,
                 const std::optional<at::Tensor>& scale,
                 int32_t heads,
                 int32_t head_dim,
                 size_t kv_host_offset,
                 size_t scale_host_offset,
                 bool selected_has_count,
                 int32_t resident_pages,
                 bool validate_only,
                 const std::optional<ExternalHotCache>& external_hot_cache = std::nullopt,
                 const std::optional<at::Tensor>& external_counters = std::nullopt,
                 const std::optional<at::Tensor>& cache_slots = std::nullopt) {
        const int64_t selected_stride = int64_t{width_} + selected_has_count;
        TORCH_CHECK(selected_stride <= std::numeric_limits<int32_t>::max(), "QSA selection stride overflow");
        checkTensor(selected, device_, at::kInt, {batch_, queries_, selected_stride});
        checkTensor(visible, device_, at::kInt, {batch_, queries_});
        checkTensor(rows, device_, at::kByte, {batch_, sizeof(HostGatherRow)});
        checkTensor(expected_generations, device_, at::kLong, {batch_});
        checkTensor(pages, device_, at::kByte, {batch_, columns_, sizeof(HostGatherPage)});
        checkTensor(device_table, device_, at::kInt, {batch_, columns_});
        TORCH_CHECK(hot_pages.defined() && hot_pages.device() == device_ && hot_pages.scalar_type() == at::kInt
                        && hot_pages.is_contiguous() && hot_pages.dim() == 2 && hot_pages.size(0) > 0
                        && hot_pages.size(0) <= std::numeric_limits<int32_t>::max()
                        && hot_pages.size(1) == hot_pages_,
                    "QSA Host gather hot_pages has inconsistent shape, stride, device or type");
        const int32_t max_slots = static_cast<int32_t>(hot_pages.size(0));
        if (cache_slots.has_value()) {
            checkTensor(*cache_slots, device_, at::kInt, {batch_});
        } else {
            TORCH_CHECK(max_slots >= batch_,
                        "QSA Host gather hot_pages requires at least batch rows without cache_slots");
        }
        TORCH_CHECK(rows.storage_offset() % alignof(HostGatherRow) == 0
                        && pages.storage_offset() % alignof(HostGatherPage) == 0,
                    "QSA Host gather metadata is misaligned");

        constexpr auto max_i32 = std::numeric_limits<int32_t>::max();
        TORCH_CHECK(kv.defined() && kv.device() == device_ && heads > 0 && heads <= max_i32 / 2
                        && head_dim > 0 && head_dim <= max_i32 / 2
                        && (kv.scalar_type() == at::kBFloat16 || kv.scalar_type() == at::kFloat8_e4m3fn)
                        && resident_pages >= 0 && resident_pages < max_i32 / page_tokens_
                        && kv.size(0) <= max_i32 / page_tokens_ - resident_pages,
                    "Invalid QSA Host gather KV pool");
        const auto kv_width = int64_t{2} * heads * page_tokens_;
        TORCH_CHECK(kv_width <= std::numeric_limits<int64_t>::max() / head_dim,
                    "QSA Host gather KV page width overflow");
        TORCH_CHECK(kv.dim() == 2 && kv.stride(1) == 1 && kv.stride(0) >= kv_width * head_dim
                        && kv.size(1) >= kv_width * head_dim,
                    "QSA Host gather requires packed HND KV");
        const auto elem_size = static_cast<int32_t>(kv.element_size());
        HostGatherPlane kv_plane{static_cast<uint8_t*>(kv.data_ptr()), kv_host_offset,
                                 static_cast<size_t>(kv.stride(0)) * elem_size, head_dim * elem_size,
                                 bytesFromTensorAddress(kv)};
        HostGatherPlane scale_plane{};
        if (kv.scalar_type() == at::kFloat8_e4m3fn) {
            TORCH_CHECK(scale && scale->defined() && scale->device() == device_
                            && scale->scalar_type() == at::kFloat && scale->dim() == 2 && scale->size(0) == kv.size(0)
                            && scale->size(1) >= kv_width && scale->stride(1) == 1 && scale->stride(0) >= kv_width,
                        "QSA Host gather requires packed FP32 K and V scales for FP8");
            scale_plane = {static_cast<uint8_t*>(scale->data_ptr()), scale_host_offset,
                           static_cast<size_t>(scale->stride(0)) * sizeof(float), sizeof(float),
                           bytesFromTensorAddress(*scale)};
        }

        const at::Tensor* addr_t    = &slot_addr_;
        const at::Tensor* gen_t     = &slot_generation_;
        const at::Tensor* atom_id_t = &slot_atom_in_page_;
        const at::Tensor* logical_t = &slot_logical_atom_;
        const at::Tensor* lru_t     = &lru_slots_;
        if (external_hot_cache.has_value()) {
            const auto& [ext_addr, ext_gen, ext_atom, ext_logical, ext_lru] = *external_hot_cache;
            checkTensor(ext_addr, device_, at::kLong, {max_slots, atoms_per_row_});
            checkTensor(ext_gen, device_, at::kLong, {max_slots, atoms_per_row_});
            checkTensor(ext_atom, device_, at::kInt, {max_slots, atoms_per_row_});
            checkTensor(ext_logical, device_, at::kInt, {max_slots, atoms_per_row_});
            checkTensor(ext_lru, device_, at::kShort, {max_slots, atoms_per_row_});
            addr_t    = &ext_addr;
            gen_t     = &ext_gen;
            atom_id_t = &ext_atom;
            logical_t = &ext_logical;
            lru_t     = &ext_lru;
        } else {
            TORCH_CHECK(max_slots == batch_,
                        "QSA Host gather internal hot cache requires hot_pages rows == batch");
        }
        const at::Tensor* counters_t = &counters_;
        if (external_counters.has_value()) {
            checkTensor(*external_counters, device_, at::kLong, {kHostGatherCounterCount});
            counters_t = &(*external_counters);
        }

        auto* resolved_rows  = reinterpret_cast<HostGatherRow*>(rows_.data_ptr());
        auto* resolved_atoms = reinterpret_cast<HostGatherAtom*>(atoms_.data_ptr());
        const HostGatherPlan plan{
            resolved_rows, reinterpret_cast<const uint64_t*>(expected_generations.const_data_ptr<int64_t>()),
            reinterpret_cast<const HostGatherPage*>(pages.const_data_ptr()), resolved_atoms,
            reinterpret_cast<HostGatherStatus*>(status_.data_ptr()), batch_, columns_, atoms_per_row_, page_tokens_,
            atom_tokens_, resident_pages + static_cast<int32_t>(kv.size(0)), heads * 2, resident_pages};

        HostHotCacheState hot_state{};
        hot_state.slot_addr         = reinterpret_cast<uint64_t*>(addr_t->data_ptr<int64_t>());
        hot_state.slot_generation   = reinterpret_cast<uint64_t*>(gen_t->data_ptr<int64_t>());
        hot_state.slot_atom_in_page = atom_id_t->data_ptr<int32_t>();
        hot_state.slot_logical_atom = logical_t->data_ptr<int32_t>();
        hot_state.lru_slots         = lru_t->data_ptr<int16_t>();
        hot_state.counters          = reinterpret_cast<uint64_t*>(counters_t->data_ptr<int64_t>());
        hot_state.hot_atoms         = atoms_per_row_;
        hot_state.max_slots         = max_slots;

        HostGatherResolve resolution{};
        resolution.input_rows        = reinterpret_cast<const HostGatherRow*>(rows.const_data_ptr());
        resolution.selected          = selected.const_data_ptr<int32_t>();
        resolution.visible_lengths   = visible.const_data_ptr<int32_t>();
        resolution.device_table      = device_table.const_data_ptr<int32_t>();
        resolution.hot_pages         = hot_pages.const_data_ptr<int32_t>();
        resolution.resolved_rows     = resolved_rows;
        resolution.resolved_atoms    = resolved_atoms;
        resolution.directory         = nullptr;
        resolution.locators          = locators_.data_ptr<int32_t>();
        resolution.queries_per_row   = queries_;
        resolution.selected_width    = width_;
        resolution.selected_stride   = static_cast<int32_t>(selected_stride);
        resolution.hot_pages_per_row = hot_pages_;
        resolution.selected_has_count = selected_has_count;
        resolution.hot_cache         = hot_state;
        resolution.unique_host_atoms = unique_host_atoms_.data_ptr<int32_t>();
        resolution.lru_scratch       = lru_scratch_.data_ptr<int16_t>();
        resolution.slot_flags        = slot_flags_.data_ptr<uint8_t>();
        resolution.hash_keys         = hash_keys_.defined() ? hash_keys_.data_ptr<int32_t>() : nullptr;
        resolution.hash_vals         = hash_vals_.defined() ? hash_vals_.data_ptr<int32_t>() : nullptr;
        resolution.hash_capacity     = hash_capacity_;
        resolution.cache_slots       = cache_slots.has_value() ? cache_slots->const_data_ptr<int32_t>() : nullptr;

        c10::cuda::CUDAGuard guard(device_);
        C10_CUDA_CHECK(resolveAndGatherHostAtoms(plan, resolution, kv_plane, scale_plane,
                                                 at::cuda::getCurrentCUDAStream(device_.index()).stream(),
                                                 validate_only));
    }

    at::Tensor locators() const {
        return locators_;
    }
    at::Tensor status() const {
        return status_;
    }
    at::Tensor hostAtomCounts() const {
        static_assert(offsetof(HostGatherRow, count) == 3 * sizeof(int32_t));
        return rows_.view(at::kInt).select(1, 3);
    }
    at::Tensor counters() const {
        return counters_;
    }

private:
    int32_t     batch_;
    int32_t     columns_;
    int32_t     queries_;
    int32_t     width_;
    int32_t     page_tokens_;
    int32_t     atom_tokens_;
    int32_t     hot_pages_;
    c10::Device device_;
    int32_t     atoms_per_row_;
    int32_t     hash_capacity_;
    at::Tensor  rows_;
    at::Tensor  atoms_;
    at::Tensor  locators_;
    at::Tensor  status_;
    at::Tensor  unique_host_atoms_;
    at::Tensor  lru_scratch_;
    at::Tensor  slot_flags_;
    at::Tensor  hash_keys_;
    at::Tensor  hash_vals_;
    at::Tensor  slot_addr_;
    at::Tensor  slot_generation_;
    at::Tensor  slot_atom_in_page_;
    at::Tensor  slot_logical_atom_;
    at::Tensor  lru_slots_;
    at::Tensor  counters_;
};

void stageQsaPrefillHostPages(const at::Tensor& device_table,
                              const at::Tensor& pages,
                              const at::Tensor& expected_generations,
                              const at::Tensor& prefix_pages,
                              const at::Tensor& row_errors,
                              const at::Tensor& staging_kv,
                              const std::optional<at::Tensor>& staging_scale,
                              const at::Tensor& patched_table,
                              const at::Tensor& staging_counter,
                              const at::Tensor& stage_jobs,
                              const std::optional<at::Tensor>& counters,
                              int32_t heads,
                              int32_t head_dim,
                              int32_t page_tokens,
                              int32_t atom_tokens,
                              size_t kv_host_offset,
                              size_t scale_host_offset,
                              int32_t resident_pages) {
    TORCH_CHECK(device_table.defined() && device_table.is_cuda() && device_table.dim() == 2,
                "QSA prefill staging requires a 2D CUDA device_table");
    const auto    device  = device_table.device();
    const int64_t batch64 = device_table.size(0);
    const int64_t cols64  = device_table.size(1);
    constexpr auto max_i32 = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(batch64 >= 0 && batch64 <= max_i32 && cols64 > 0 && cols64 <= max_i32 && heads > 0
                    && heads <= max_i32 / 2 && head_dim > 0 && head_dim <= max_i32 / 2 && page_tokens > 0
                    && atom_tokens > 0 && page_tokens % atom_tokens == 0 && resident_pages > 0,
                "Invalid QSA prefill staging geometry");
    const auto batch   = static_cast<int32_t>(batch64);
    const auto columns = static_cast<int32_t>(cols64);
    if (batch == 0) {
        return;
    }

    checkTensor(device_table, device, at::kInt, {batch, columns});
    checkTensor(pages, device, at::kByte, {batch, columns, sizeof(HostGatherPage)});
    checkTensor(expected_generations, device, at::kLong, {batch});
    checkTensor(prefix_pages, device, at::kInt, {batch});
    checkTensor(row_errors, device, at::kInt, {batch});
    checkTensor(patched_table, device, at::kInt, {batch, columns});
    checkTensor(staging_counter, device, at::kInt, {1});
    TORCH_CHECK(pages.storage_offset() % alignof(HostGatherPage) == 0,
                "QSA prefill staging host page descriptors are misaligned");

    TORCH_CHECK(staging_kv.defined() && staging_kv.device() == device
                    && (staging_kv.scalar_type() == at::kBFloat16 || staging_kv.scalar_type() == at::kFloat8_e4m3fn)
                    && staging_kv.dim() == 2 && staging_kv.size(0) >= 2 && staging_kv.stride(1) == 1
                    && staging_kv.size(0) <= max_i32 / page_tokens - resident_pages,
                "Invalid QSA prefill staging KV pool");
    const auto staging_capacity = static_cast<int32_t>(staging_kv.size(0) - 1);
    checkTensor(stage_jobs, device, at::kInt, {staging_capacity, 3});
    if (counters.has_value()) {
        checkTensor(*counters, device, at::kLong, {kHostGatherCounterCount});
    }

    const auto kv_width = int64_t{2} * heads * page_tokens;
    TORCH_CHECK(kv_width <= std::numeric_limits<int64_t>::max() / head_dim && staging_kv.size(1) >= kv_width * head_dim
                    && staging_kv.stride(0) >= kv_width * head_dim,
                "QSA prefill staging requires packed HND KV");
    const auto elem_size = static_cast<int32_t>(staging_kv.element_size());
    HostGatherPlane kv_plane{static_cast<uint8_t*>(staging_kv.data_ptr()),
                             kv_host_offset,
                             static_cast<size_t>(staging_kv.stride(0)) * elem_size,
                             head_dim * elem_size,
                             bytesFromTensorAddress(staging_kv)};
    HostGatherPlane scale_plane{};
    if (staging_kv.scalar_type() == at::kFloat8_e4m3fn) {
        TORCH_CHECK(staging_scale && staging_scale->defined() && staging_scale->device() == device
                        && staging_scale->scalar_type() == at::kFloat && staging_scale->dim() == 2
                        && staging_scale->size(0) == staging_kv.size(0) && staging_scale->size(1) >= kv_width
                        && staging_scale->stride(1) == 1 && staging_scale->stride(0) >= kv_width,
                    "QSA prefill staging requires packed FP32 K and V scales for FP8");
        scale_plane = {static_cast<uint8_t*>(staging_scale->data_ptr()),
                       scale_host_offset,
                       static_cast<size_t>(staging_scale->stride(0)) * sizeof(float),
                       sizeof(float),
                       bytesFromTensorAddress(*staging_scale)};
    }

    PrefillHostStagePlan plan{};
    plan.device_table         = device_table.const_data_ptr<int32_t>();
    plan.pages                = reinterpret_cast<const HostGatherPage*>(pages.const_data_ptr());
    plan.expected_generations = reinterpret_cast<const uint64_t*>(expected_generations.const_data_ptr<int64_t>());
    plan.prefix_pages         = prefix_pages.const_data_ptr<int32_t>();
    plan.row_errors           = row_errors.data_ptr<int32_t>();
    plan.patched_table        = patched_table.data_ptr<int32_t>();
    plan.staging_counter      = staging_counter.data_ptr<int32_t>();
    plan.stage_jobs           = stage_jobs.data_ptr<int32_t>();
    plan.counters             = counters.has_value() ? reinterpret_cast<uint64_t*>(counters->data_ptr<int64_t>()) : nullptr;
    plan.batch                = batch;
    plan.page_columns         = columns;
    plan.page_tokens          = page_tokens;
    plan.atom_tokens          = atom_tokens;
    plan.resident_pages       = resident_pages;
    plan.staging_capacity     = staging_capacity;
    plan.kv_planes            = heads * 2;

    c10::cuda::CUDAGuard guard(device);
    C10_CUDA_CHECK(stagePrefillHostPages(plan, kv_plane, scale_plane,
                                         at::cuda::getCurrentCUDAStream(device.index()).stream()));
}

}  // namespace

void registerPyQsaHostGather(py::module& module) {
    py::class_<QsaHostGatherWorkspace>(module, "QsaHostGatherWorkspace")
        .def(py::init<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, c10::Device>())
        .def("resolve",
             &QsaHostGatherWorkspace::resolve,
             py::arg("selected"),
             py::arg("visible"),
             py::arg("rows"),
             py::arg("expected_generations"),
             py::arg("pages"),
             py::arg("device_table"),
             py::arg("hot_pages"),
             py::arg("kv"),
             py::arg("scale"),
             py::arg("heads"),
             py::arg("head_dim"),
             py::arg("kv_host_offset"),
             py::arg("scale_host_offset"),
             py::arg("selected_has_count"),
             py::arg("resident_pages"),
             py::arg("validate_only"),
             py::arg("hot_cache")   = std::nullopt,
             py::arg("counters")    = std::nullopt,
             py::arg("cache_slots") = std::nullopt)
        .def("reset_hot_cache", &QsaHostGatherWorkspace::resetHotCache)
        .def("reset_counters", &QsaHostGatherWorkspace::resetCounters)
        .def("read_counters", &QsaHostGatherWorkspace::readCounters)
        .def_property_readonly("locators", &QsaHostGatherWorkspace::locators)
        .def_property_readonly("status", &QsaHostGatherWorkspace::status)
        .def_property_readonly("host_atom_counts", &QsaHostGatherWorkspace::hostAtomCounts)
        .def_property_readonly("counters", &QsaHostGatherWorkspace::counters);

    module.def("stage_qsa_prefill_host_pages",
               &stageQsaPrefillHostPages,
               py::arg("device_table"),
               py::arg("pages"),
               py::arg("expected_generations"),
               py::arg("prefix_pages"),
               py::arg("row_errors"),
               py::arg("staging_kv"),
               py::arg("staging_scale"),
               py::arg("patched_table"),
               py::arg("staging_counter"),
               py::arg("stage_jobs"),
               py::arg("counters"),
               py::arg("heads"),
               py::arg("head_dim"),
               py::arg("page_tokens"),
               py::arg("atom_tokens"),
               py::arg("kv_host_offset"),
               py::arg("scale_host_offset"),
               py::arg("resident_pages"));
}

}  // namespace rtp_llm
