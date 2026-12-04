#pragma once

#include <queue>
#include <vector>

#include <torch/extension.h>

namespace rtp_llm {

struct TensorHolder {
    static constexpr size_t kReleasedHoldRounds = 2;

    std::vector<torch::Tensor>             tensors;
    std::queue<std::vector<torch::Tensor>> clear_tensors;

    void hold_host(const torch::Tensor& tensor) {
        if (tensor.defined() && tensor.device().is_cpu()) {
            tensors.push_back(tensor);
        }
    }

    void hold(const torch::Tensor& tensor) {
        if (tensor.defined()) {
            tensors.push_back(tensor);
        }
    }

    void release() {
        // Move the current hold set into clear_tensors. Keep two released
        // rounds alive so tensors created for async H2D/D2H copies or CUDA
        // kernels are not freed until the third release point.
        clear_tensors.push(std::move(tensors));
        tensors.clear();
        while (clear_tensors.size() > kReleasedHoldRounds) {
            clear_tensors.pop();
        }
    }

    // Same retention, but pushes expired rounds to a sink instead of destroying
    // them on the caller thread. Pinned tensor destruction can block in the
    // CUDA driver, which is unsafe on the coordinated forward path.
    template<typename Sink>
    void releaseDeferred(Sink& sink) {
        clear_tensors.push(std::move(tensors));
        tensors.clear();
        while (clear_tensors.size() > kReleasedHoldRounds) {
            sink.submit(std::move(clear_tensors.front()));
            clear_tensors.pop();
        }
    }
};

}  // namespace rtp_llm
