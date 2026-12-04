// Compiled ViT jobs contain only ATen tensors. Neither queue owns Python objects.
#pragma once

#include <ATen/hip/HIPEvent.h>
#include <c10/core/InferenceMode.h>
#include <c10/hip/HIPGuard.h>
#include <torch/custom_class.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cuda.h>

#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <mutex>
#include <set>
#include <thread>

namespace rtp_vit {
class ForwardResult : public torch::CustomClassHolder {
public:
    ForwardResult(int64_t id, std::vector<at::Tensor> inputs)
        : id_(id), inputs_(std::move(inputs)) {}

    int64_t id() const { return id_; }

    std::vector<at::Tensor> wait() {
        if (finished_.isCreated()) finished_.synchronize();
        if (error_) std::rethrow_exception(error_);
        return outputs_;
    }

private:
    friend class FixedGridWorkers;
    int64_t id_;
    // Keep source storage alive until the consumer has waited on finished_.
    std::vector<at::Tensor> inputs_;
    std::vector<at::Tensor> outputs_;
    at::cuda::CUDAEvent input_ready_, finished_;
    std::exception_ptr error_;
};

class FixedGridWorkers : public torch::CustomClassHolder {
    using Job = c10::intrusive_ptr<ForwardResult>;

public:
    FixedGridWorkers(std::string path, int64_t lanes, int64_t device, std::vector<at::Tensor> weights)
        : lanes_(lanes), device_(device), weights_(std::move(weights)), runner_(path, lanes, "cuda:" + std::to_string(device)) {
        TORCH_CHECK(lanes > 0, "ViT needs at least one execution lane");
    }

    // A first concurrent launch on cold ROCm/MIOpen lanes can stall inside
    // library initialization. Warm each actual worker and stream before the
    // server advertises readiness; propagate initialization failures to startup.
    void start() { start_impl({}); }

    void start_dynamic(std::vector<at::Tensor> tables) {
        TORCH_CHECK(tables.size() == 3, "ViT needs position, cosine and sine tables");
        start_impl(std::move(tables));
    }

private:
    void start_impl(std::vector<at::Tensor> tables) {
        TORCH_CHECK(workers_.empty(), "ViT forward pool already started");
        image_arity_ = tables.empty() ? 1 : 4;
        std::set<c10::StreamId> streams;
        try {
            for (int64_t lane = 0; lane < lanes_; ++lane) {
                auto stream = c10::hip::getStreamFromPool(false, device_);
                TORCH_CHECK(streams.insert(stream.id()).second, "ViT needs distinct HIP streams");
                std::promise<void> initialized;
                auto ready = initialized.get_future();
                workers_.emplace_back([this, stream, tables, initialized = std::move(initialized)]() mutable {
                    try {
                        c10::InferenceMode inference;
                        c10::hip::HIPStreamGuard guard(stream);
                        auto pixels = at::zeros({720, 1536}, at::TensorOptions()
                                .device(at::Device(at::kCUDA, device_)).dtype(at::kBFloat16));
                        auto warmup = std::move(tables);  // Release warmup inputs before serving jobs.
                        warmup.insert(warmup.begin(), pixels);
                        run_image(warmup.data());
                        stream.synchronize();
                    } catch (...) {
                        initialized.set_exception(std::current_exception());
                        return;
                    }
                    initialized.set_value();
                    run(stream);
                });
                ready.get();
            }
        } catch (...) {
            stop();
            join();
            throw;
        }
    }

public:
    ~FixedGridWorkers() {
        stop();
        join();
    }

    void submit(int64_t id, std::vector<at::Tensor> inputs) {
        TORCH_CHECK(id >= 0 && !inputs.empty() && inputs.size() % image_arity_ == 0, "invalid ViT batch");
        auto job = c10::make_intrusive<ForwardResult>(id, std::move(inputs));
        bool has_device_input = false;
        for (const auto& input : job->inputs_) {
            if (input.is_cuda()) {
                TORCH_CHECK(input.get_device() == device_, "ViT input is on another device");
                has_device_input = true;
            }
        }
        if (has_device_input)
            job->input_ready_.record(at::cuda::getCurrentHIPStreamMasqueradingAsCUDA(device_));
        {
            std::lock_guard lock(mutex_);
            TORCH_CHECK(!stopping_, "ViT forward pool is closed");
            queue_.push_back(std::move(job));
        }
        changed_.notify_all();
    }

    std::optional<Job> take() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return !completed_.empty() || (stopping_ && outstanding_workers_ == 0 && queue_.empty()); });
        if (completed_.empty()) return std::nullopt;
        auto job = std::move(completed_.front());
        completed_.pop_front();
        return job;
    }

    void stop() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
    }

    std::string input_spec() { return runner_.get_call_spec().at(0); }

    // Used when an eager/mixed batch needs the same graph and parameter bindings.
    at::Tensor encode(const at::Tensor& pixels) {
        TORCH_CHECK(image_arity_ == 1, "dynamic image requires geometry tables");
        return run_image(&pixels);
    }

    at::Tensor encode_dynamic(const std::vector<at::Tensor>& image) {
        TORCH_CHECK(image_arity_ == 4 && image.size() == 4, "invalid dynamic ViT image");
        return run_image(image.data());
    }

private:
    at::Tensor run_image(const at::Tensor* image) {
        const auto& pixels = image[0];
        TORCH_CHECK(pixels.dim() == 2 && pixels.size(1) == 1536, "invalid ViT patch layout");
        const auto n = pixels.size(0);
        auto inputs = weights_;  // Shallow tensor handles; weight storage stays shared.
        inputs.push_back(pixels.to(at::Device(at::kCUDA, device_), at::kBFloat16, true).contiguous());
        if (image_arity_ == 4) {
            TORCH_CHECK(n >= 8 && n <= 65536 && n % 4 == 0, "invalid dynamic ViT patch count");
            for (size_t i = 1; i < image_arity_; ++i) {
                const auto& table = image[i];
                TORCH_CHECK(table.is_cuda() && table.get_device() == device_ &&
                            table.scalar_type() == at::kBFloat16 && table.is_contiguous() &&
                            table.dim() == 2 && table.size(0) == n && table.size(1) == (i == 1 ? 1152 : 72),
                            "invalid dynamic ViT geometry tensor ", i);
                inputs.push_back(table);
            }
        } else {
            TORCH_CHECK(n == 720, "invalid fixed-grid ViT shape");
        }
        return runner_.run(inputs, c10::hip::getCurrentHIPStream(device_).stream()).at(0);
    }

    void join() {
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    void run(c10::hip::HIPStream stream) {
        c10::InferenceMode inference;
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop_front();
                ++outstanding_workers_;
            }
            try {
                c10::hip::HIPStreamGuard guard(stream);
                at::cuda::HIPStreamMasqueradingAsCUDA lane(stream);
                job->input_ready_.block(lane);
                for (size_t i = 0; i < job->inputs_.size(); i += image_arity_) {
                    job->outputs_.push_back(run_image(job->inputs_.data() + i));
                }
                job->finished_.record(lane);
            } catch (...) {
                job->error_ = std::current_exception();
                // A partially submitted batch can still be reading its inputs.
                try { stream.synchronize(); } catch (...) {}
            }
            {
                std::lock_guard lock(mutex_);
                completed_.push_back(std::move(job));
                --outstanding_workers_;
            }
            changed_.notify_all();
        }
    }

    size_t image_arity_ = 1;
    const int64_t lanes_;
    const int64_t device_;
    const std::vector<at::Tensor> weights_;
    torch::inductor::AOTIModelContainerRunnerCuda runner_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopping_ = false;
    size_t outstanding_workers_ = 0;
    std::deque<Job> queue_, completed_;
    std::vector<std::thread> workers_;
};
}  // namespace rtp_vit
