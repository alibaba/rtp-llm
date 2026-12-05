#include "rtp_llm/models_py/bindings/cuda/QsaHostGatherOp.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <limits>

#include "rtp_llm/models_py/bindings/cuda/kernels/qsa_host_gather.h"

namespace rtp_llm {
namespace py = pybind11;
namespace {

using namespace qsa;

void checkTensor(const at::Tensor& tensor, c10::Device device, at::ScalarType type, at::IntArrayRef shape) {
    TORCH_CHECK(tensor.defined() && tensor.device() == device && tensor.scalar_type() == type
                    && tensor.is_contiguous() && tensor.sizes().equals(shape),
                "QSA Host gather input has inconsistent shape, stride, device or type");
}

size_t bytesFromTensorAddress(const at::Tensor& tensor) {
    const auto bytes = tensor.storage().nbytes();
    const auto offset = static_cast<size_t>(tensor.storage_offset());
    TORCH_CHECK(offset <= bytes / tensor.element_size(), "QSA Host gather tensor offset is outside its storage");
    return bytes - offset * tensor.element_size();
}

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
                        && hot_pages > 0 && hot_pages <= 65535 / (page_tokens / atom_tokens),
                    "Invalid QSA Host gather workspace geometry");
        atoms_per_row_ = hot_pages * (page_tokens / atom_tokens);
        const auto bytes = at::TensorOptions().device(device).dtype(at::kByte);
        const auto ints = at::TensorOptions().device(device).dtype(at::kInt);
        const int64_t logical_atoms = int64_t{columns} * (page_tokens / atom_tokens);
        rows_ = at::empty({batch, sizeof(HostGatherRow)}, bytes);
        atoms_ = at::empty({batch, atoms_per_row_, sizeof(HostGatherAtom)}, bytes);
        directory_ = at::empty({batch, logical_atoms}, ints);
        locators_ = at::empty({batch, queries, selected_width}, ints);
        status_ = at::empty({batch}, bytes);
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
                 bool validate_only) {
        const int64_t selected_stride = int64_t{width_} + selected_has_count;
        TORCH_CHECK(selected_stride <= std::numeric_limits<int32_t>::max(), "QSA selection stride overflow");
        checkTensor(selected, device_, at::kInt, {batch_, queries_, selected_stride});
        checkTensor(visible, device_, at::kInt, {batch_, queries_});
        checkTensor(rows, device_, at::kByte, {batch_, sizeof(HostGatherRow)});
        checkTensor(expected_generations, device_, at::kLong, {batch_});
        checkTensor(pages, device_, at::kByte, {batch_, columns_, sizeof(HostGatherPage)});
        checkTensor(device_table, device_, at::kInt, {batch_, columns_});
        checkTensor(hot_pages, device_, at::kInt, {batch_, hot_pages_});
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

        auto* resolved_rows = reinterpret_cast<HostGatherRow*>(rows_.data_ptr());
        auto* resolved_atoms = reinterpret_cast<HostGatherAtom*>(atoms_.data_ptr());
        const HostGatherPlan plan{
            resolved_rows, reinterpret_cast<const uint64_t*>(expected_generations.const_data_ptr<int64_t>()),
            reinterpret_cast<const HostGatherPage*>(pages.const_data_ptr()), resolved_atoms,
            reinterpret_cast<HostGatherStatus*>(status_.data_ptr()), batch_, columns_, atoms_per_row_, page_tokens_,
            atom_tokens_, resident_pages + static_cast<int32_t>(kv.size(0)), heads * 2, resident_pages};
        const HostGatherResolve resolution{
            reinterpret_cast<const HostGatherRow*>(rows.const_data_ptr()), selected.const_data_ptr<int32_t>(),
            visible.const_data_ptr<int32_t>(), device_table.const_data_ptr<int32_t>(), hot_pages.const_data_ptr<int32_t>(),
            resolved_rows, resolved_atoms, directory_.data_ptr<int32_t>(), locators_.data_ptr<int32_t>(),
            queries_, width_, static_cast<int32_t>(selected_stride), hot_pages_, selected_has_count};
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
    at::Tensor  rows_;
    at::Tensor  atoms_;
    at::Tensor  directory_;
    at::Tensor  locators_;
    at::Tensor  status_;
};

}  // namespace

void registerPyQsaHostGather(py::module& module) {
    py::class_<QsaHostGatherWorkspace>(module, "QsaHostGatherWorkspace")
        .def(py::init<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, c10::Device>())
        .def("resolve", &QsaHostGatherWorkspace::resolve)
        .def_property_readonly("locators", &QsaHostGatherWorkspace::locators)
        .def_property_readonly("status", &QsaHostGatherWorkspace::status)
        .def_property_readonly("host_atom_counts", &QsaHostGatherWorkspace::hostAtomCounts);
}

}  // namespace rtp_llm
