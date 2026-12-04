#include "rtp_llm/models_py/bindings/core/CacheStoreAsyncWriter.h"
#include "autil/LockFreeThreadPool.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/DevicePin.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <chrono>
#include <stdexcept>

namespace rtp_llm {

CacheStoreAsyncWriter::CacheStoreAsyncWriter(int device_id): device_id_(device_id) {}

CacheStoreAsyncWriter::~CacheStoreAsyncWriter() {
    if (state_ == State::RUNNING) {
        RTP_LLM_LOG_WARNING("CacheStoreAsyncWriter destroyed while RUNNING — "
                            "caller should call waitAllDone() before destruction");
    }
    if (thread_pool_) {
        thread_pool_->stop();
    }
}

// IDLE -> RUNNING. Lazily starts the workers on first real use so constructing
// the model at an SCR checkpoint does not create idle cache-store threads.
void CacheStoreAsyncWriter::init(bool track_store_completions) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    RTP_LLM_CHECK_WITH_INFO(state_ == State::IDLE,
                            "CacheStoreAsyncWriter::init() called while already RUNNING. "
                            "Must call waitAllDone() before re-initializing.");
    RTP_LLM_CHECK_WITH_INFO(
        !store_completion_state_,
        "CacheStoreAsyncWriter requires waitStoreCompletions() before re-initializing a tracked cycle");

    if (!thread_pool_) {
        constexpr size_t kThreadCount = 3;
        constexpr size_t kQueueSize   = 10000;
        auto pool = std::make_shared<autil::LockFreeThreadPool>(kThreadCount, kQueueSize, nullptr, "CacheStoreAsync");
        RTP_LLM_CHECK_WITH_INFO(pool->start(), "CacheStoreAsyncWriter: failed to start thread pool");
        thread_pool_ = std::move(pool);
    }

    pending_count_.store(0, std::memory_order_relaxed);
    stored_exception_ = nullptr;
    store_completion_state_ = track_store_completions ? std::make_shared<StoreCompletionState>() : nullptr;
    state_            = State::RUNNING;
}

CacheStoreAsyncWriter::StoreCompletionCallback CacheStoreAsyncWriter::registerStoreCompletion() {
    std::shared_ptr<StoreCompletionState> completion;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        RTP_LLM_CHECK_WITH_INFO(state_ == State::RUNNING,
                                "CacheStoreAsyncWriter store registration requires a RUNNING cycle");
        completion = store_completion_state_;
    }
    if (!completion) {
        return {};
    }
    {
        std::lock_guard<std::mutex> lock(completion->mutex);
        ++completion->pending_count;
    }
    auto completed = std::make_shared<std::atomic<bool>>(false);
    return [completion, completed](std::exception_ptr exception) {
        if (completed->exchange(true)) {
            return;
        }
        std::lock_guard<std::mutex> lock(completion->mutex);
        if (exception && !completion->exception) {
            completion->exception = exception;
        }
        --completion->pending_count;
        completion->cv.notify_all();
    };
}

void CacheStoreAsyncWriter::waitStoreCompletions() {
    std::shared_ptr<StoreCompletionState> completion;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        RTP_LLM_CHECK_WITH_INFO(state_ == State::IDLE,
                                "CacheStoreAsyncWriter requires waitAllDone() before waiting for publication");
        completion = store_completion_state_;
    }
    if (!completion) {
        return;
    }
    std::exception_ptr exception;
    {
        std::unique_lock<std::mutex> lock(completion->mutex);
        // Bound a failed transport without adding a new runtime environment knob.
        if (!completion->cv.wait_for(
                lock, std::chrono::seconds(30), [&]() { return completion->pending_count == 0; })) {
            throw std::runtime_error("timed out waiting for cache-store publication");
        }
        exception = completion->exception;
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        store_completion_state_.reset();
    }
    if (exception) {
        std::rethrow_exception(exception);
    }
}

// Enqueue a task to the background thread pool. Must be in RUNNING state.
void CacheStoreAsyncWriter::submit(std::function<void()> task) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    RTP_LLM_CHECK_WITH_INFO(state_ == State::RUNNING,
                            "CacheStoreAsyncWriter::submit() called when not RUNNING. "
                            "Call init() first.");

    pending_count_.fetch_add(1, std::memory_order_acq_rel);

    auto wrapped = [this, task = std::move(task)]() {
        pinThreadToDeviceOnce(device_id_);
        try {
            task();
        } catch (...) {
            {
                std::lock_guard<std::mutex> ex_lock(exception_mutex_);
                if (!stored_exception_) {
                    stored_exception_ = std::current_exception();
                }
            }
            RTP_LLM_LOG_ERROR("CacheStoreAsyncWriter: background task threw an exception");
        }
        if (pending_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(wait_mutex_);
            wait_cv_.notify_all();
        }
    };

    auto rc = thread_pool_->pushTask(std::move(wrapped));
    if (rc != autil::ThreadPoolBase::ERROR_NONE) {
        pending_count_.fetch_sub(1, std::memory_order_acq_rel);
        RTP_LLM_CHECK_WITH_INFO(false,
                                "CacheStoreAsyncWriter: pushTask failed (rc=%d). "
                                "Queue full or thread pool in bad state.",
                                static_cast<int>(rc));
    }
}

// Block until all submitted tasks complete, then RUNNING -> IDLE.
// Re-throws the first stored exception after state transition.
void CacheStoreAsyncWriter::waitAllDone() {
    RTP_LLM_PROFILE_SCOPE("cache_store_async_writer.waitAllDone");
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        RTP_LLM_CHECK_WITH_INFO(state_ == State::RUNNING,
                                "CacheStoreAsyncWriter::waitAllDone() called when not RUNNING. "
                                "Call init() first.");
    }

    {
        std::unique_lock<std::mutex> lock(wait_mutex_);
        wait_cv_.wait(lock, [this]() { return pending_count_.load(std::memory_order_acquire) == 0; });
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_ = State::IDLE;
    }

    if (stored_exception_) {
        auto ex           = stored_exception_;
        stored_exception_ = nullptr;
        std::rethrow_exception(ex);
    }
}

}  // namespace rtp_llm
