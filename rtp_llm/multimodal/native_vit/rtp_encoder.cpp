#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>
#include <torch/custom_class.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cuda.h>

#include "native_forward.h"

namespace {
class FixedGridEncoder : public torch::CustomClassHolder {
 public:
    FixedGridEncoder(const std::string& library, int64_t lanes, int64_t device)
        : device_(device), runner_(library, lanes, "cuda:" + std::to_string(device)) {}

    at::Tensor run(const at::Tensor& input) {
        TORCH_CHECK(input.is_cuda() && input.get_device() == device_);
        TORCH_CHECK(input.scalar_type() == at::kBFloat16 && input.is_contiguous());
        TORCH_CHECK(input.dim() == 2 && input.size(0) == 720 && input.size(1) == 1536);
        auto stream = c10::hip::getCurrentHIPStream(device_);
        return runner_.run({input}, stream.stream()).at(0);
    }

 private:
    int64_t device_;
    torch::inductor::AOTIModelContainerRunnerCuda runner_;
};
}

TORCH_LIBRARY(mi308x_aoti, m) {
    m.class_<rtp_vit::ForwardResult>("ForwardResult")
        .def("id", &rtp_vit::ForwardResult::id)
        .def("wait", &rtp_vit::ForwardResult::wait);
    m.class_<rtp_vit::FixedGridWorkers>("FixedGridWorkers")
        .def(torch::init<std::string, int64_t, int64_t, std::vector<at::Tensor>>())
        .def("start", &rtp_vit::FixedGridWorkers::start)
        .def("start_dynamic", &rtp_vit::FixedGridWorkers::start_dynamic)
        .def("encode_dynamic", &rtp_vit::FixedGridWorkers::encode_dynamic)
        .def("submit", &rtp_vit::FixedGridWorkers::submit)
        .def("take", &rtp_vit::FixedGridWorkers::take)
        .def("stop", &rtp_vit::FixedGridWorkers::stop)
        .def("input_spec", &rtp_vit::FixedGridWorkers::input_spec)
        .def("encode", &rtp_vit::FixedGridWorkers::encode);
    m.class_<FixedGridEncoder>("FixedGridEncoder")
        .def(torch::init<std::string, int64_t, int64_t>())
        .def("run", &FixedGridEncoder::run);
}
