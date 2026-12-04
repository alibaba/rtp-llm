#include "forward_workers.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
namespace py = pybind11;

// At most one admitted batch per worker. RTP retains ownership of the waiting
// queue, request deadlines, chunking and result futures.
class ForwardWorkers {
public:
    explicit ForwardWorkers(size_t count) : state_(std::make_shared<State>(count)) {
        if (count == 0) {
            throw std::invalid_argument("forward worker count must be positive");
        }
        threads_.reserve(count);
        try {
            for (size_t lane = 0; lane < count; ++lane) {
                std::lock_guard lock(state_->mutex);
                threads_.emplace_back(&ForwardWorkers::run, state_, lane);
                ++state_->live;
            }
        } catch (...) {
            stop_and_detach();
            throw;
        }
    }

    ~ForwardWorkers() { stop_and_detach(); }

    bool wait_capacity(double seconds) {
        std::unique_lock lock(state_->mutex);
        state_->changed.wait_for(lock, std::chrono::duration<double>(seconds), [&] {
            return state_->stopped || state_->active < state_->capacity;
        });
        return !state_->stopped && state_->active < state_->capacity;
    }

    void submit(py::function run_batch) {
        {
            std::lock_guard lock(state_->mutex);
            if (state_->stopped) {
                throw std::runtime_error("ViT forward workers are closed");
            }
            if (state_->active == state_->capacity) {
                throw std::runtime_error("ViT forward workers have no free stream");
            }
            state_->queue.push_back(run_batch.ptr());
            run_batch.release();  // Ownership moves to the worker.
            ++state_->active;
        }
        state_->changed.notify_all();
    }

    bool close(double seconds) {
        stop();
        std::unique_lock lock(state_->mutex);
        const bool drained = state_->changed.wait_for(
            lock, std::chrono::duration<double>(seconds), [&] { return state_->live == 0; });
        if (!drained) {
            return false;
        }
        // The mutex also serializes repeated or concurrent close() calls.
        for (auto& worker : threads_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        return true;
    }

private:
    struct State {
        explicit State(size_t count) : capacity(count) {}
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<PyObject*> queue;
        const size_t capacity;
        size_t active = 0;
        size_t live = 0;
        bool stopped = false;
    };

    void stop() {
        {
            std::lock_guard lock(state_->mutex);
            state_->stopped = true;
        }
        state_->changed.notify_all();
    }

    void stop_and_detach() {
        stop();
        // An abandoned executor may be destroyed with the GIL held, even by
        // its own final callback. Each worker still owns State until it exits.
        for (auto& worker : threads_) {
            if (worker.joinable()) {
                worker.detach();
            }
        }
    }

    static void run(const std::shared_ptr<State>& state, size_t lane) {
        for (;;) {
            PyObject* callback;
            {
                std::unique_lock lock(state->mutex);
                state->changed.wait(lock, [&] { return state->stopped || !state->queue.empty(); });
                if (state->queue.empty()) {
                    --state->live;
                    state->changed.notify_all();
                    return;
                }
                callback = state->queue.front();
                state->queue.pop_front();
            }
            {
                py::gil_scoped_acquire gil;
                auto job = py::reinterpret_steal<py::function>(callback);
                try {
                    job(lane);
                } catch (py::error_already_set& error) {
                    error.discard_as_unraisable(job);
                }
            }
            {
                std::lock_guard lock(state->mutex);
                --state->active;
            }
            state->changed.notify_all();
        }
    }

    std::shared_ptr<State> state_;
    std::vector<std::thread> threads_;
};
}  // namespace

void bind_forward_workers(pybind11::module_& module) {
    py::class_<ForwardWorkers>(module, "ForwardWorkers")
        .def(py::init<size_t>())
        .def("wait_capacity", &ForwardWorkers::wait_capacity, py::call_guard<py::gil_scoped_release>())
        .def("submit", &ForwardWorkers::submit)
        .def("close", &ForwardWorkers::close, py::call_guard<py::gil_scoped_release>());
}
