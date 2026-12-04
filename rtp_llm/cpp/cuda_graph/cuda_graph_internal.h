#pragma once

#include <string>
#include <pybind11/pybind11.h>
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace py = pybind11;
namespace rtp_llm {
namespace cuda_graph_internal {

class ScopedCudaGraphWarmupForwardFlag {
public:
    ScopedCudaGraphWarmupForwardFlag() { pushCudaGraphWarmupForwardFlag(); }
    ~ScopedCudaGraphWarmupForwardFlag() { popCudaGraphWarmupForwardFlag(); }
};

class ScopedEnvFlag {
public:
    ScopedEnvFlag(const char* name, const char* value): name_(name) {
        py::gil_scoped_acquire gil;
        auto environ = py::module_::import("os").attr("environ");
        py::str py_name(name_);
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
            py::str py_name(name_);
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
    std::string name_, old_value_;
    bool        had_old_value_ = false;
};

inline void callPrepareCudaGraph(py::object attn_pyobj, PyModelInputs& inputs) {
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
        for (auto item : attn_pyobj.cast<py::dict>()) {
            const auto tag = py::cast<std::string>(item.first);
            const auto it  = inputs.attention_inputs_by_tag.find(tag);
            RTP_LLM_CHECK_WITH_INFO(it != inputs.attention_inputs_by_tag.end(), "missing tag=%s", tag.c_str());
            auto impl = item.second;
            RTP_LLM_CHECK_WITH_INFO(py::hasattr(impl, "prepare_cuda_graph"), "no prepare_cuda_graph for tag=%s", tag.c_str());
            impl.attr("prepare_cuda_graph")(it->second);
        }
        return;
    }
    if (py::hasattr(attn_pyobj, "prepare_cuda_graph")) {
        attn_pyobj.attr("prepare_cuda_graph")(inputs.attention_inputs_by_tag);
    }
}

}  // namespace cuda_graph_internal
}  // namespace rtp_llm
