#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/distribute/CpuTpBroadcaster.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include <memory>
#include <mutex>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <string>
#include <utility>

namespace py = pybind11;

namespace rtp_llm {

// ============================================================
// Static ops (weight preprocessing)
// ============================================================

torch::Tensor preprocessWeightScale(torch::Tensor weight, torch::Tensor scale) {
    (void)scale;
    return weight;
}

// ============================================================
// Communication ops (Python callbacks via pybind11 + CpuTpBroadcaster)
// ============================================================

namespace {
std::mutex g_comm_mutex;

// Avoid destroying static Python objects after interpreter finalization.
py::function* g_broadcast_fn = nullptr;
py::function* g_allreduce_fn = nullptr;
py::function* g_allgather_fn = nullptr;
py::function* g_isend_fn     = nullptr;
py::function* g_irecv_fn     = nullptr;

void clearCommOpsUnlocked() {
    py::function broadcast_fn;
    py::function allreduce_fn;
    py::function allgather_fn;
    py::function isend_fn;
    py::function irecv_fn;
    if (g_broadcast_fn != nullptr) {
        broadcast_fn = std::move(*g_broadcast_fn);
        delete g_broadcast_fn;
        g_broadcast_fn = nullptr;
    }
    if (g_allreduce_fn != nullptr) {
        allreduce_fn = std::move(*g_allreduce_fn);
        delete g_allreduce_fn;
        g_allreduce_fn = nullptr;
    }
    if (g_allgather_fn != nullptr) {
        allgather_fn = std::move(*g_allgather_fn);
        delete g_allgather_fn;
        g_allgather_fn = nullptr;
    }
    if (g_isend_fn != nullptr) {
        isend_fn = std::move(*g_isend_fn);
        delete g_isend_fn;
        g_isend_fn = nullptr;
    }
    if (g_irecv_fn != nullptr) {
        irecv_fn = std::move(*g_irecv_fn);
        delete g_irecv_fn;
        g_irecv_fn = nullptr;
    }
}

class PythonP2PWork final: public P2PWork {
public:
    PythonP2PWork(py::object work, torch::Tensor tensor): work_(std::move(work)), tensor_(std::move(tensor)) {}

    ~PythonP2PWork() override {
        py::gil_scoped_acquire gil;
        work_ = py::object();
    }

    void wait() override {
        py::gil_scoped_acquire gil;
        /** PyTorch's CUDA caching allocator delays memory reuse until NCCL communication completes. */
        work_.attr("wait")();
    }

    bool isCompleted() override {
        py::gil_scoped_acquire gil;
        /** NCCL reports GPU completion or an error; wait() is needed to distinguish success.
         * Gloo P2P updates its completion state only through wait(), so polling cannot replace its cleanup wait. */
        return work_.attr("is_completed")().cast<bool>();
    }

private:
    py::object    work_;
    torch::Tensor tensor_;
};

std::unique_ptr<P2PWork> runP2PCallback(const torch::Tensor& tensor,
                                        int64_t              global_peer,
                                        const std::string&   group_name,
                                        py::function**       callback,
                                        const char*          callback_name) {
    py::gil_scoped_acquire gil;
    py::function           fn;
    {
        std::lock_guard<std::mutex> lock(g_comm_mutex);
        if (*callback != nullptr) {
            fn = **callback;
        }
    }
    RTP_LLM_CHECK_WITH_INFO(
        static_cast<bool>(fn), "%s called but its callback is not registered via register_comm_ops", callback_name);
    py::object work = fn(tensor, global_peer, group_name);
    return std::make_unique<PythonP2PWork>(std::move(work), tensor);
}
}  // anonymous namespace

void execBroadcast(const BroadcastParams& params) {
    py::function           fn;
    py::gil_scoped_acquire gil;
    {
        std::lock_guard<std::mutex> lock(g_comm_mutex);
        if (g_broadcast_fn != nullptr) {
            fn = *g_broadcast_fn;
        }
    }
    RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(fn),
                            "execBroadcast called but broadcast callback not registered via register_comm_ops");
    py::list tensors;
    for (auto& t : params.buffers)
        tensors.append(t);
    fn(tensors, params.root, static_cast<int>(params.mode));
}

void execBroadcastCpu(const BroadcastParams& params) {
    RTP_LLM_CHECK_WITH_INFO(
        params.root == 0, "execBroadcastCpu supports only root=0; got %ld", static_cast<long>(params.root));
    RTP_LLM_CHECK_WITH_INFO(params.mode == ParallelMode::TP,
                            "execBroadcastCpu supports only ParallelMode::TP; got %d",
                            static_cast<int>(params.mode));

    auto& broadcaster = CpuTpBroadcaster::instance();
    if (broadcaster.isInitialized()) {
        for (auto& tensor : params.buffers) {
            RTP_LLM_CHECK_WITH_INFO(tensor.is_cpu(),
                                    "execBroadcastCpu requires CPU tensors (got device=%s)",
                                    tensor.device().str().c_str());
            auto contiguous = tensor.contiguous();
            broadcaster.broadcast(contiguous.data_ptr(), contiguous.nbytes(), params.root);
            if (!contiguous.is_same(tensor)) {
                tensor.copy_(contiguous);
            }
        }
        return;
    }
    execBroadcast(params);
    execSyncCommunication(false);
    cudaSyncAndCheck();
}

bool isCpuTpBroadcasterInitialized() {
    return CpuTpBroadcaster::instance().isInitialized();
}

AllReduceOutput execAllReduce(const AllReduceParams& params) {
    py::function           fn;
    py::gil_scoped_acquire gil;
    {
        std::lock_guard<std::mutex> lock(g_comm_mutex);
        if (g_allreduce_fn != nullptr) {
            fn = *g_allreduce_fn;
        }
    }
    RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(fn),
                            "execAllReduce called but allreduce callback not registered via register_comm_ops");
    auto result = fn(params.buffer,
                     static_cast<int>(params.op),
                     static_cast<int>(params.mode),
                     params.dest.defined() ? py::cast(params.dest) : py::none());
    return AllReduceOutput{result.cast<torch::Tensor>()};
}

void execAllGather(const AllGatherParams& params) {
    py::function           fn;
    py::gil_scoped_acquire gil;
    {
        std::lock_guard<std::mutex> lock(g_comm_mutex);
        if (g_allgather_fn != nullptr) {
            fn = *g_allgather_fn;
        }
    }
    RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(fn),
                            "execAllGather called but allgather callback not registered via register_comm_ops");
    py::list recv_list, send_list;
    for (auto& t : params.recv_buffers)
        recv_list.append(t);
    for (auto& t : params.send_buffers)
        send_list.append(t);
    fn(recv_list, static_cast<int>(params.mode), send_list, params.inplace);
}

std::unique_ptr<P2PWork> execISend(const torch::Tensor& tensor, int64_t global_peer, const std::string& group_name) {
    return runP2PCallback(tensor, global_peer, group_name, &g_isend_fn, "execISend");
}

std::unique_ptr<P2PWork> execIRecv(torch::Tensor& tensor, int64_t global_peer, const std::string& group_name) {
    return runP2PCallback(tensor, global_peer, group_name, &g_irecv_fn, "execIRecv");
}

void execSyncCommunication(bool timeout) {
    (void)timeout;  // Python ops are synchronous
}

void execSyncCommunication(ParallelMode mode, bool timeout) {
    (void)mode;
    (void)timeout;  // Python ops are synchronous
}

// ============================================================
// Pybind registration
// ============================================================

void registerExecCtxOps(pybind11::module& m) {
    m.def("get_device_id", &getDeviceId);
    m.def("cuda_graph_warmup_forward_enabled", &cudaGraphWarmupForwardEnabled);
    m.def("preprocess_weight_scale", &preprocessWeightScale, py::arg("weight"), py::arg("scale"));

    m.def("init_exec_ctx", [](size_t device_id) { initRuntime(device_id); }, py::arg("device_id"));

    m.def(
        "register_comm_ops",
        [](py::function broadcast_fn,
           py::function allreduce_fn,
           py::function allgather_fn,
           py::function isend_fn,
           py::function irecv_fn) {
            std::lock_guard<std::mutex> lock(g_comm_mutex);
            clearCommOpsUnlocked();
            g_broadcast_fn = new py::function(std::move(broadcast_fn));
            g_allreduce_fn = new py::function(std::move(allreduce_fn));
            g_allgather_fn = new py::function(std::move(allgather_fn));
            g_isend_fn     = new py::function(std::move(isend_fn));
            g_irecv_fn     = new py::function(std::move(irecv_fn));
        },
        py::arg("broadcast_fn"),
        py::arg("allreduce_fn"),
        py::arg("allgather_fn"),
        py::arg("isend_fn"),
        py::arg("irecv_fn"),
        "Register Python callbacks for C++ communication ops.");

    m.def(
        "clear_comm_ops",
        []() {
            std::lock_guard<std::mutex> lock(g_comm_mutex);
            clearCommOpsUnlocked();
        },
        "Clear registered Python communication callbacks.");

    m.def(
        "init_cpu_tp_broadcaster",
        [](int tp_rank, int tp_size, const std::string& base_path) {
            py::gil_scoped_release release;
            CpuTpBroadcaster::instance().initialize(tp_rank, tp_size, base_path);
        },
        py::arg("tp_rank"),
        py::arg("tp_size"),
        py::arg("base_path"));

    m.def("destroy_cpu_tp_broadcaster", []() {
        py::gil_scoped_release release;
        CpuTpBroadcaster::instance().reset();
    });
}

}  // namespace rtp_llm
