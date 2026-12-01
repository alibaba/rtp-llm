// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

namespace vllm_torchtpu::btc {

// A submission and each of its DMA events hold the batch until all are done.
template <class EventApi> class TpuDmaBatch {
  using Event = typename EventApi::Event;
  using Error = typename EventApi::Error;
  using Completion = void (*)(void *, std::uint32_t);

public:
  template <class Launch>
  static void submit(EventApi api, std::size_t count, Launch launch,
                     Completion done, void *context) noexcept {
    if (!count) {
      done(context, true);
      return;
    }
    TpuDmaBatch *batch;
    try {
      batch = new TpuDmaBatch(api, count, done, context);
    } catch (...) {
      done(context, false); // No PJRT call was made.
      return;
    }
    for (std::size_t i = 0; i < count; ++i) {
      Event *event = nullptr;
      const bool launched = batch->record(launch(i, event));
      if (launched && !event) {
        // PJRT accepted an async copy without any way to prove it is done.
        std::fputs("BTC: PJRT accepted a DMA without a completion event\n", stderr);
        std::terminate();
      }
      // Even a failed launch can return an event which must be drained.
      const bool tracked = event && batch->track(event);
      if (!launched || !tracked)
        break;
    }
    batch->release();
  }

private:
  TpuDmaBatch(EventApi api, std::size_t count, Completion done, void *context)
      : api_(api), done_(done), context_(context) {
    events_.reserve(count);
  }

  bool record(Error *error) noexcept {
    if (!error)
      return true;
    ok_.store(false, std::memory_order_relaxed);
    api_.discard(error);
    return false;
  }

  bool track(Event *event) noexcept {
    events_.push_back(event);  // Capacity is reserved before the first DMA.
    remaining_.fetch_add(1, std::memory_order_relaxed);
    if (record(api_.onReady(event, [](Error *error, void *context) {
          auto *batch = static_cast<TpuDmaBatch *>(context);
          batch->record(error);
          batch->release();
        }, this)))
      return true;
    // Callback registration failed. Await the still-live event before release.
    record(api_.await(event));
    release();
    return false;
  }

  void release() noexcept {
    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) != 1)
      return;
    std::unique_ptr<TpuDmaBatch> retired(this);
    for (auto *event : events_)
      record(api_.destroy(event));
    done_(context_, ok_.load(std::memory_order_relaxed));
  }

  EventApi api_;
  Completion done_;
  void *context_;
  std::vector<Event *> events_;
  std::atomic<std::size_t> remaining_{1};
  std::atomic<bool> ok_{true};
};

} // namespace vllm_torchtpu::btc
