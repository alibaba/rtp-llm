#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <c10/core/InferenceMode.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include "forward_workers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;

struct PreparedImage {
    at::Tensor pixel_values;
    at::Tensor grid_thw;
    double queue_us;
    double execution_us;
    size_t worker;
    int64_t started_ns;
    int64_t ended_ns;
};

double elapsed_us(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - begin).count();
}

int64_t monotonic_ns(Clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

// Python round() uses ties-to-even, including for patch-grid dimensions.
int64_t round_grid(int64_t value, int64_t factor) {
    const int64_t units = value / factor;
    const int64_t remainder = value % factor;
    const bool round_up = 2 * remainder > factor || (2 * remainder == factor && units % 2);
    return (units + round_up) * factor;
}

std::pair<int64_t, int64_t> smart_resize(
    int64_t height, int64_t width, int64_t factor, int64_t min_pixels, int64_t max_pixels) {
    TORCH_CHECK(std::max(height, width) <= 200 * std::min(height, width),
                "aspect ratio exceeds 200");
    auto h = round_grid(height, factor);
    auto w = round_grid(width, factor);
    const double original_pixels = double(height) * width;
    if (double(h) * w > max_pixels) {
        const double ratio = std::sqrt(original_pixels / max_pixels);
        h = std::max<int64_t>(1, std::floor(height / ratio / factor)) * factor;
        w = std::max<int64_t>(1, std::floor(width / ratio / factor)) * factor;
    } else if (double(h) * w < min_pixels) {
        const double ratio = std::sqrt(min_pixels / original_pixels);
        h = std::ceil(height * ratio / factor) * factor;
        w = std::ceil(width * ratio / factor) * factor;
    }
    return {h, w};
}

enum class ImageFormat { Jpeg, Png, Webp };

class UnsupportedImage : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class QueueFull : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DeadlineExceeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

ImageFormat image_format(std::string_view input) {
    if (input.substr(0, 3) == "\xff\xd8\xff") {
        return ImageFormat::Jpeg;
    }
    if (input.substr(0, 8) == "\x89PNG\r\n\x1a\n") {
        return ImageFormat::Png;
    }
    if (input.size() >= 12 && input.substr(0, 4) == "RIFF" && input.substr(8, 4) == "WEBP") {
        // TorchVision does not apply EXIF orientation for WebP.
        if (input.size() >= 30 && input.substr(12, 4) == "VP8X") {
            const auto flags = static_cast<uint8_t>(input[20]);
            if (flags & 0x0a) {
                throw UnsupportedImage("WebP with animation or EXIF requires the existing media path");
            }
        }
        return ImageFormat::Webp;
    }
    throw UnsupportedImage("expected a single JPEG, PNG or WebP image");
}

#ifdef __linux__
struct WebpDecoder {
    using GetInfo = int (*)(const uint8_t*, size_t, int*, int*);
    using DecodeRgb = uint8_t* (*)(const uint8_t*, size_t, uint8_t*, size_t, int);

    // The ROCm TorchVision wheel may omit WebP while the runtime library
    // remains available in the container. Keep the decoder mapped for workers.
    void* library = dlopen("libwebp.so.7", RTLD_NOW | RTLD_LOCAL);
    GetInfo info = library ? reinterpret_cast<GetInfo>(dlsym(library, "WebPGetInfo")) : nullptr;
    DecodeRgb decode = library ? reinterpret_cast<DecodeRgb>(dlsym(library, "WebPDecodeRGBInto")) : nullptr;
};

std::optional<at::Tensor> decode_webp(std::string_view input) {
    static const WebpDecoder webp;
    if (!webp.info || !webp.decode) {
        return std::nullopt;
    }
    const auto* encoded = reinterpret_cast<const uint8_t*>(input.data());
    int width = 0, height = 0;
    if (!webp.info(encoded, input.size(), &width, &height) || width <= 0 || height <= 0) {
        throw UnsupportedImage("invalid WebP dimensions");
    }
    // Apply the existing media path's decompression limit for large inputs.
    if (int64_t(width) * height > 89478485) {
        throw UnsupportedImage("large WebP requires the existing media path");
    }
    auto pixels = at::empty({height, width, 3}, at::kByte);
    if (!webp.decode(encoded, input.size(), pixels.data_ptr<uint8_t>(), pixels.numel(), 3 * width)) {
        throw UnsupportedImage("could not decode WebP");
    }
    return pixels.permute({2, 0, 1});
}
#endif

at::Tensor decode(const std::string& message) {
    const auto format = image_format(message);
#ifdef __linux__
    if (format == ImageFormat::Webp) {
        if (auto pixels = decode_webp(message)) {
            return std::move(*pixels);
        }
    }
#endif
    // The queued job owns the bytes for the duration of this native decoder call.
    auto encoded = at::from_blob(const_cast<char*>(message.data()), {int64_t(message.size())}, at::kByte);
    const auto& op = c10::Dispatcher::singleton().findSchemaOrThrow("image::decode_image", "");
    constexpr int64_t rgb = 3;  // torchvision.io.ImageReadMode.RGB
    c10::Stack args{encoded, rgb, format != ImageFormat::Webp};
    try {
        op.callBoxed(&args);
    } catch (const c10::OutOfMemoryError&) {
        throw;
    } catch (const c10::Error& error) {
        throw UnsupportedImage(error.what_without_backtrace());
    }
    auto pixels = std::move(args.back()).toTensor();
    if (pixels.scalar_type() != at::kByte || pixels.dim() != 3 || pixels.size(0) != 3) {
        throw UnsupportedImage("expected an 8-bit RGB image after decode");
    }
    return pixels;
}

class Processor {
public:
    Processor(int64_t patch_size, int64_t temporal_size, int64_t merge_size,
              int64_t min_pixels, int64_t max_pixels, double rescale,
              const std::vector<float>& mean, const std::vector<float>& std)
        : patch_(patch_size), temporal_(temporal_size), merge_(merge_size),
          min_pixels_(min_pixels), max_pixels_(max_pixels) {
        TORCH_CHECK(patch_ > 0 && temporal_ > 0 && merge_ > 0, "patch dimensions must be positive");
        TORCH_CHECK(min_pixels_ > 0 && max_pixels_ >= min_pixels_, "invalid pixel limits");
        TORCH_CHECK(std::isfinite(rescale) && rescale > 0, "rescale factor must be positive");
        TORCH_CHECK(mean.size() == 3 && std.size() == 3, "expected RGB mean and standard deviation");
        for (size_t i = 0; i < 3; ++i) {
            TORCH_CHECK(std::isfinite(mean[i]) && std::isfinite(std[i]) && std[i] > 0,
                        "invalid normalization statistics");
        }
        // Match the fast processor's fused rescale/normalize.
        mean_ = at::tensor(mean).view({3, 1, 1}).mul(1.0 / rescale);
        std_ = at::tensor(std).view({3, 1, 1}).mul(1.0 / rescale);
    }

    std::pair<at::Tensor, at::Tensor> operator()(const std::string& encoded) const {
        auto rgb = decode(encoded);
        const auto [height, width] = smart_resize(
            rgb.size(1), rgb.size(2), patch_ * merge_, min_pixels_, max_pixels_);
        if (height != rgb.size(1) || width != rgb.size(2)) {
            auto input = rgb.unsqueeze(0);
            // Match torchvision v2 so ATen allocates a channels-last output
            // and can write the resized RGB pixels without repacking them.
            if (input.is_contiguous(at::MemoryFormat::ChannelsLast) && input.stride(0) != input.numel()) {
                auto strides = input.strides().vec();
                strides[0] = input.numel();
                input = input.as_strided(input.sizes(), strides);
            }
            rgb = at::_upsample_bicubic2d_aa(input, {height, width}, false).squeeze(0);
        }
        auto pixels = rgb.to(at::kFloat).sub_(mean_).div_(std_);
        const auto grid_h = height / patch_;
        const auto grid_w = width / patch_;
        // One image repeats the same frame along the temporal patch axis.
        // Pack patches by merged cell, intra-cell row / col, channel, time, and pixel.
        auto patches = pixels.unsqueeze(1).expand({3, temporal_, height, width})
            .reshape({3, temporal_, grid_h / merge_, merge_, patch_, grid_w / merge_, merge_, patch_})
            .permute({2, 5, 3, 6, 0, 1, 4, 7})
            .reshape({grid_h * grid_w, 3 * temporal_ * patch_ * patch_});
        return {std::move(patches), at::tensor({int64_t(1), grid_h, grid_w}, at::kLong).view({1, 3})};
    }

private:
    int64_t patch_, temporal_, merge_, min_pixels_, max_pixels_;
    at::Tensor mean_, std_;
};

class Pending {
public:
    explicit Pending(std::future<PreparedImage> result) : result_(std::move(result)) {}
    PreparedImage get(std::optional<double> timeout) const {
        if (timeout && result_.wait_for(std::chrono::duration<double>(*timeout)) != std::future_status::ready) {
            throw DeadlineExceeded("ViT preprocessing wait timed out");
        }
        return result_.get();
    }

private:
    std::shared_future<PreparedImage> result_;
};

class WorkerPool {
public:
    WorkerPool(size_t workers, size_t max_queued, int64_t patch_size, int64_t temporal_size,
               int64_t merge_size, int64_t min_pixels, int64_t max_pixels, double rescale,
               const std::vector<float>& mean, const std::vector<float>& std)
        : processor_(patch_size, temporal_size, merge_size, min_pixels, max_pixels, rescale, mean, std),
          max_queued_(max_queued) {
        TORCH_CHECK(workers > 0 && max_queued > 0, "worker count and queue capacity must be positive");
        try {
            for (size_t index = 0; index < workers; ++index) {
                workers_.emplace_back(&WorkerPool::run, this, index);
            }
        } catch (...) {
            close();
            throw;
        }
    }

    ~WorkerPool() { close(); }

    Pending submit(std::string bytes, std::optional<double> timeout) {
        const auto now = Clock::now();
        if (timeout && (!std::isfinite(*timeout) || *timeout <= 0)) {
            throw DeadlineExceeded("ViT preprocessing deadline exceeded before submit");
        }
        std::optional<Clock::time_point> deadline;
        if (timeout) {
            deadline = now + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(*timeout));
        }
        Task task{std::move(bytes), now, deadline, {}};
        Pending pending(task.result.get_future());
        {
            std::lock_guard lock(mutex_);
            if (stopping_) {
                throw std::runtime_error("preprocess worker pool is closed");
            }
            if (queue_.size() >= max_queued_) {
                throw QueueFull("preprocess worker queue is full");
            }
            queue_.push_back(std::move(task));
        }
        wake_.notify_one();
        return pending;
    }

    void close() {
        std::call_once(close_once_, [this] {
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            wake_.notify_all();
            for (auto& worker : workers_) {
                worker.join();
            }
        });
    }

private:
    struct Task {
        std::string bytes;
        Clock::time_point queued_at;
        std::optional<Clock::time_point> deadline;
        std::promise<PreparedImage> result;
    };

    void run(size_t index) {
        at::init_num_threads();
        c10::InferenceMode inference;
        while (true) {
            Task task;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) {
                    return;
                }
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            const auto started = Clock::now();
            try {
                if (task.deadline && started >= *task.deadline) {
                    throw DeadlineExceeded("ViT preprocessing deadline exceeded in the queue");
                }
                auto [pixels, grid] = processor_(task.bytes);
                const auto ended = Clock::now();
                task.result.set_value({std::move(pixels), std::move(grid),
                    elapsed_us(task.queued_at, started), elapsed_us(started, ended), index,
                    monotonic_ns(started), monotonic_ns(ended)});
            } catch (...) {
                task.result.set_exception(std::current_exception());
            }
        }
    }

    Processor processor_;
    const size_t max_queued_;
    std::deque<Task> queue_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::once_flag close_once_;
    bool stopping_ = false;
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("decode_rgb", [](py::bytes image) {
        std::string bytes = image;
        py::gil_scoped_release release;
        return decode(bytes);
    });
    module.def("inline_tensor_payload", [](const at::Tensor& value) {
        at::Tensor cpu;
        {
            py::gil_scoped_release release;
            cpu = value.cpu().contiguous();
        }
        py::bytes payload(nullptr, cpu.nbytes());
        char* dst = PyBytes_AS_STRING(payload.ptr());
        if (cpu.nbytes()) {
            py::gil_scoped_release release;
            std::memcpy(dst, cpu.const_data_ptr(), cpu.nbytes());
        }
        return payload;
    });
    py::register_exception<UnsupportedImage>(module, "UnsupportedImage", PyExc_RuntimeError);
    py::register_exception<QueueFull>(module, "QueueFull", PyExc_RuntimeError);
    py::register_exception<DeadlineExceeded>(module, "DeadlineExceeded", PyExc_TimeoutError);
    bind_forward_workers(module);
    py::class_<PreparedImage>(module, "PreparedImage")
        .def_readonly("pixel_values", &PreparedImage::pixel_values)
        .def_readonly("grid_thw", &PreparedImage::grid_thw)
        .def_readonly("queue_us", &PreparedImage::queue_us)
        .def_readonly("execution_us", &PreparedImage::execution_us)
        .def_readonly("worker", &PreparedImage::worker)
        .def_readonly("started_ns", &PreparedImage::started_ns)
        .def_readonly("ended_ns", &PreparedImage::ended_ns);
    py::class_<Pending>(module, "Pending")
        .def("get", &Pending::get, py::arg("timeout") = py::none(), py::call_guard<py::gil_scoped_release>());
    py::class_<WorkerPool>(module, "WorkerPool")
        .def(py::init<size_t, size_t, int64_t, int64_t, int64_t, int64_t, int64_t, double,
                      const std::vector<float>&, const std::vector<float>&>())
        .def("submit", [](WorkerPool& pool, py::bytes image, std::optional<double> timeout) {
            std::string bytes = image;
            py::gil_scoped_release release;
            return pool.submit(std::move(bytes), timeout);
        }, py::arg("image"), py::arg("timeout") = py::none())
        .def("close", &WorkerPool::close, py::call_guard<py::gil_scoped_release>());
}
