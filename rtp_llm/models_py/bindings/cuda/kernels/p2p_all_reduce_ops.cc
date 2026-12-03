#include "rtp_llm/models_py/bindings/cuda/kernels/p2p_all_reduce.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <torch/library.h>

#include <memory>
#include <tuple>
#include <vector>

namespace rtp_llm {
namespace {

std::vector<int64_t> tensorToInt64Vec(const at::Tensor& t, const char* name) {
    RTP_LLM_CHECK_WITH_INFO(
        t.defined() && t.device().is_cpu() && t.scalar_type() == torch::kInt64 && t.is_contiguous() && t.dim() == 1,
        "%s must be a 1D contiguous CPU int64 tensor",
        name);
    const int64_t* ptr = t.data_ptr<int64_t>();
    return std::vector<int64_t>(ptr, ptr + t.numel());
}

int64_t barrierBufferBytesOp(int64_t world_size, int64_t max_barrier_ctas) {
    return p2pArBarrierBufferBytes(world_size, max_barrier_ctas);
}

std::tuple<int64_t, at::Tensor> allocIpcBufferOp(int64_t size_bytes) {
    return p2pArAllocIpcBuffer(size_bytes);
}

int64_t openIpcHandleOp(const at::Tensor& handle_bytes) {
    return p2pArOpenIpcHandle(handle_bytes);
}

void closeIpcHandleOp(int64_t dev_ptr) {
    p2pArCloseIpcHandle(dev_ptr);
}

void freeBufferOp(int64_t dev_ptr) {
    p2pArFreeBuffer(dev_ptr);
}

int64_t queryMaxResidentCtasOp() {
    return p2pArQueryMaxResidentCtas();
}

int64_t createWorkspaceOp(int64_t           world_size,
                          int64_t           rank,
                          const at::Tensor& staging_ptrs,
                          const at::Tensor& barrier_ptrs,
                          int64_t           slot_bytes,
                          int64_t           max_barrier_ctas,
                          int64_t           resident_ctas) {
    return p2pArCreateWorkspace(world_size,
                                rank,
                                tensorToInt64Vec(staging_ptrs, "staging_ptrs"),
                                tensorToInt64Vec(barrier_ptrs, "barrier_ptrs"),
                                slot_bytes,
                                max_barrier_ctas,
                                resident_ctas);
}

void destroyWorkspaceOp(int64_t handle) {
    p2pArDestroyWorkspace(handle);
}

void allReduceBf16Op(int64_t           handle,
                       const at::Tensor& input,
                       at::Tensor&       output,
                       int64_t           algo,
                       int64_t           twoshot_half_bytes,
                       int64_t           max_ctas) {
    p2pArAllReduceBf16(handle, input, output, algo, twoshot_half_bytes, max_ctas);
}

std::unique_ptr<torch::Library> registerRtpP2pArLibrary() {
    auto& dispatcher = c10::Dispatcher::singleton();
    if (dispatcher.findSchema({"rtp_p2p_ar::all_reduce_bf16", ""}).has_value()
        || dispatcher.findSchema({"rtp_p2p_ar::create_workspace", ""}).has_value()) {
        return nullptr;
    }
    auto lib = std::make_unique<torch::Library>(torch::Library::DEF, "rtp_p2p_ar", std::nullopt, __FILE__, __LINE__);
    lib->def("barrier_buffer_bytes(int world_size, int max_barrier_ctas=1024) -> int", &barrierBufferBytesOp);
    lib->def("alloc_ipc_buffer(int size_bytes) -> (int, Tensor)", &allocIpcBufferOp);
    lib->def("open_ipc_handle(Tensor handle_bytes) -> int", &openIpcHandleOp);
    lib->def("close_ipc_handle(int dev_ptr) -> ()", &closeIpcHandleOp);
    lib->def("free_buffer(int dev_ptr) -> ()", &freeBufferOp);
    lib->def("query_max_resident_ctas() -> int", &queryMaxResidentCtasOp);
    lib->def(
        "create_workspace(int world_size, int rank, Tensor staging_ptrs, Tensor barrier_ptrs, "
        "int slot_bytes, int max_barrier_ctas, int resident_ctas) -> int",
        &createWorkspaceOp);
    lib->def("destroy_workspace(int handle) -> ()", &destroyWorkspaceOp);
    lib->def(
        "all_reduce_bf16(int handle, Tensor(a) input, Tensor(a!) output, "
        "int algo=0, int twoshot_half_bytes=0, int max_ctas=0) -> ()",
        &allReduceBf16Op);
    return lib;
}

const std::unique_ptr<torch::Library> kRtpP2pArLibrary = registerRtpP2pArLibrary();

}  // namespace
}  // namespace rtp_llm
