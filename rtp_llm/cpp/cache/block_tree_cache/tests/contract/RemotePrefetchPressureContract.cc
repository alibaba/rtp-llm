#include "block_tree_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {
using block_tree_cache::Batch;
using block_tree_cache::CacheRef;
using block_tree_cache::Plan;
using block_tree_cache::bytes;

const char* case_name = "";

void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << case_name << ": " << message << ": " << btc_last_error() << '\n';
        std::abort();
    }
}

struct Fixture {
    explicit Fixture(size_t slots = 6, std::vector<btc_group> groups = {{0, BTC_FULL, 1, 0, 1, nullptr, 0, 0}},
                     bool release_local = true, bool writeback = true, std::vector<uint32_t> ranks = {0}):
        memory(slots, 0) {
        const uint32_t storage = 4;
        std::vector<btc_route> routes{
            {BTC_WORK_DEVICE_TO_HOST, ranks.data(), ranks.size()}, {BTC_WORK_HOST_TO_DEVICE, ranks.data(), ranks.size()},
            {BTC_WORK_REMOTE_QUERY, &storage, 1}, {BTC_WORK_REMOTE_TO_HOST, &storage, 1}};
        if (writeback) {
            routes.push_back({BTC_WORK_HOST_TO_REMOTE, &storage, 1});
        }
        btc_config config{};
        config.abi_version = btc_abi_version();
        config.name_space = bytes("remote pressure");
        config.key_tokens = 1;
        config.groups = groups.data();
        config.group_count = groups.size();
        config.host_slots = slots;
        config.routes = routes.data();
        config.route_count = routes.size();
        config.release_local_pages = release_local;
        const btc_host_region region{{memory.data(), memory.size()}, 1, 1};
        check(btc_open_with_host_region(&config, &region, &handle) == BTC_OK, "open mapped Host cache");
    }

    void close() {
        while (btc_drain(handle) == BTC_PENDING) {
            const auto batch = poll();
            const auto view = btc_batch_get(batch.get());
            check(view.work_count > 0, "drain owns outstanding work");
            for (size_t i = 0; i < view.work_count; ++i) {
                check(view.work[i].kind == BTC_WORK_RELEASE, "all writes and reads have settled");
                finish(view.work[i]);
            }
        }
        check(btc_close(handle) == BTC_OK, "close");
    }

    Batch poll() const {
        Batch batch;
        check(CacheRef(handle).poll(batch) == BTC_OK, "poll");
        return batch;
    }

    Plan match(uint64_t request, std::initializer_list<std::string_view> keys, btc_status expected,
               bool remote = true, size_t max_loads = SIZE_MAX, const uint32_t* selected = nullptr) const {
        std::vector<btc_bytes> path;
        for (auto key : keys) {
            path.push_back(bytes(key));
        }
        const btc_limits limits{keys.size(), selected, selected ? 1u : 0u, nullptr, 0, max_loads, remote};
        Plan plan;
        check(CacheRef(handle).match(request, {path.data(), path.size()}, limits, plan) == expected, "match");
        check(static_cast<bool>(plan) == (expected == BTC_OK), "only a final match returns a plan");
        return plan;
    }

    Plan pollMatch(uint64_t request, btc_status expected = BTC_OK) const {
        Plan plan;
        check(CacheRef(handle).pollMatch(request, plan) == expected, "poll the admitted match");
        check(static_cast<bool>(plan) == (expected == BTC_OK), "only a final poll returns a plan");
        return plan;
    }

    void complete(btc_operation operation, uint32_t actor, btc_result result, bool safe, bool committed,
                  const std::vector<btc_remote_object>& objects = {}) const {
        const btc_receipt receipt{operation, actor, result, safe, committed, objects.data(), objects.size()};
        check(btc_complete(handle, &receipt, 1) == BTC_OK, "receipt");
    }

    void finish(const btc_work& command, const std::vector<btc_remote_object>& objects = {}) const {
        for (size_t i = 0; i < command.participant_count; ++i) {
            complete(command.id, command.participants[i], BTC_SUCCESS, true, true, objects);
        }
    }

    static const btc_work& only(const Batch& batch, btc_work_kind kind, size_t pages) {
        const auto view = btc_batch_get(batch.get());
        if (view.work_count != 1 || view.work[0].kind != kind || view.work[0].page_count != pages) {
            std::cerr << "Expected one work item with kind=" << kind << " pages=" << pages
                      << ". Actual items=" << view.work_count << '\n';
            for (size_t i = 0; i < view.work_count; ++i) {
                std::cerr << "  kind=" << view.work[i].kind << " pages=" << view.work[i].page_count << '\n';
            }
            check(false, "unexpected transfer batch");
        }
        return view.work[0];
    }

    static const btc_work& find(const Batch& batch, btc_work_kind kind) {
        const auto view = btc_batch_get(batch.get());
        for (size_t i = 0; i < view.work_count; ++i) {
            if (view.work[i].kind == kind) {
                return view.work[i];
            }
        }
        check(false, "expected a pending operation of this kind");
        std::abort();
    }

    void release(const Batch& batch, uint64_t pool, size_t pages) {
        const auto& command = only(batch, BTC_WORK_RELEASE, pages);
        for (size_t i = 0; i < pages; ++i) {
            check(command.pages[i].source_count == 1 && command.pages[i].source[0].pool == pool,
                  "release belongs to the expected pool");
        }
        finish(command);
    }

    bool event(const Batch& batch, uint64_t request, btc_event_kind kind) const {
        const auto view = btc_batch_get(batch.get());
        for (size_t i = 0; i < view.event_count; ++i) {
            if (view.events[i].request == request && view.events[i].kind == kind) {
                return true;
            }
        }
        return false;
    }

    uint8_t& host(btc_position position, btc_page page) {
        btc_buffer buffer{};
        check(page.pool == BTC_HOST_POOL
                  && btc_host_slot_buffer(handle, position.group, page.slot, &buffer) == BTC_OK
                  && buffer.size == 1, "resolve real Host bytes");
        return *static_cast<uint8_t*>(buffer.data);
    }

    void resident(std::string_view key, uint64_t index, uint32_t group = 0) {
        residentPath({key}, index, group);
    }

    void publishPath(const std::vector<std::string_view>& keys, uint64_t index, uint32_t group) {
        const btc_page source{1, index, 1, index};
        const btc_binding row{{group, keys.size()}, &source, 1};
        std::vector<btc_bytes> path;
        for (const auto key : keys) {
            path.push_back(bytes(key));
        }
        check(btc_publish(handle, {path.data(), path.size()}, path.size(), &row, 1) == BTC_OK, "publish Device page");
    }

    void residentPath(const std::vector<std::string_view>& keys, uint64_t index,
                      uint32_t group = 0, bool concurrent = false) {
        const btc_page source{1, index, 1, index};
        publishPath(keys, index, group);
        if (!concurrent) {
            check(btc_batch_get(poll().get()).work_count == 0, "publish alone leaves Device unmodified");
        }
        check(btc_demote(handle, source.pool, 1, &source, 1, 1) == BTC_OK, "demote eligible Device page");
        const auto staging = poll();
        const auto& copy = find(staging, BTC_WORK_DEVICE_TO_HOST);
        check(copy.page_count == 1, "demote only the admitted Device page");
        host(copy.pages[0].position, copy.pages[0].target[0]) = static_cast<uint8_t>(index);
        finish(copy);
        const auto settled = poll();
        const auto& returned = find(settled, BTC_WORK_RELEASE);
        check(returned.page_count == 1 && returned.pages[0].source[0].pool == source.pool,
              "demotion returns only the original Device page");
        finish(returned);
    }

    void fillHost() {
        for (uint64_t i = 1; i <= 5; ++i) {
            resident("old-" + std::to_string(i), i);
        }
    }

    void replyToQuery(size_t pages) {
        const auto batch = poll();
        const auto& query = only(batch, BTC_WORK_REMOTE_QUERY, pages);
        std::vector<btc_remote_object> objects;
        for (size_t i = 0; i < query.page_count; ++i) {
            objects.push_back({query.pages[i].position, bytes("committed remote replica")});
        }
        finish(query, objects);
    }

    std::vector<uint8_t> memory;
    btc_cache* handle = nullptr;
};

void four_pages_with_one_initial_slot() {
    Fixture cache;
    cache.fillHost();
    const std::initializer_list<std::string_view> keys{"k1", "k2", "k3", "k4"};
    cache.match(1, keys, BTC_PENDING);
    Fixture::only(cache.poll(), BTC_WORK_REMOTE_QUERY, 4);
    cache.pollMatch(1, BTC_PENDING);
    cache.match(1, keys, BTC_PENDING);
    cache.pollMatch(1, BTC_PENDING);
    cache.match(2, keys, BTC_PENDING);
    cache.replyToQuery(4);
    auto batch = cache.poll();
    const auto& spill = Fixture::only(batch, BTC_WORK_HOST_TO_REMOTE, 3);
    std::set<uint64_t> spilled_slots;
    std::set<std::string> spilled_keys;
    for (size_t i = 0; i < spill.page_count; ++i) {
        check(cache.host(spill.pages[i].position, spill.pages[i].source[0]) == i + 1,
              "writeback preserves the selected cold Host bytes until safe completion");
        spilled_slots.insert(spill.pages[i].source[0].slot);
        check(spill.pages[i].position.group == 0 && spill.pages[i].position.end_token == 1,
              "the cold Host victims share a group and end position");
        const auto& key = spill.pages[i].key;
        spilled_keys.emplace(static_cast<const char*>(key.data), key.size);
    }
    check(spilled_slots.size() == 3, "only the foreground deficit is written back");
    check(spilled_keys == std::set<std::string>{"old-1", "old-2", "old-3"},
          "distinct keys at the same depth survive Host writeback batching");
    check(btc_cancel(cache.handle, 1) == BTC_OK, "cancelling one joined request preserves the other");
    cache.finish(spill);
    batch = cache.poll();
    cache.pollMatch(2, BTC_PENDING);
    check(cache.event(batch, 1, BTC_EVENT_CANCELLED), "cancel notification is local to the first waiter");
    cache.release(batch, BTC_HOST_POOL, 3);
    batch = cache.poll();
    const auto& read = Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 4);
    std::set<uint64_t> targets;
    for (size_t i = 0; i < read.page_count; ++i) {
        check(read.pages[i].target_count == 1, "one Host destination per remote page");
        const auto page = read.pages[i].target[0];
        cache.host(read.pages[i].position, page) = 20 + read.pages[i].position.end_token;
        targets.insert(page.slot);
    }
    check(targets.size() == 4, "all four destinations were reserved together");
    cache.finish(read);
    check(cache.event(cache.poll(), 2, BTC_EVENT_PROGRESS), "surviving waiter resumes after the batch warms");
    const auto plan = cache.pollMatch(2);
    const auto view = btc_plan_get(plan.get());
    check(view.ready_tokens == 0 && view.recoverable_tokens == 4, "confirmed Host prefix is ready to bind");
    std::array<btc_page, 4> device{};
    std::vector<btc_binding> bindings;
    for (size_t i = 0; i < device.size(); ++i) {
        device[i] = {1, 20 + i, 1, 20 + i};
        bindings.push_back({{0, i + 1}, &device[i], 1});
    }
    check(btc_bind(cache.handle, plan.get(), bindings.data(), bindings.size()) == BTC_WAITING, "bind four Device pages");
    batch = cache.poll();
    const auto& load = Fixture::only(batch, BTC_WORK_HOST_TO_DEVICE, 4);
    for (size_t i = 0; i < load.page_count; ++i) {
        check(cache.host(load.pages[i].position, load.pages[i].source[0]) == 20 + load.pages[i].position.end_token,
              "Host to Device uses the exact bytes returned by the remote read");
    }
    cache.finish(load);
    batch = cache.poll();
    check(cache.event(batch, 2, BTC_EVENT_READY), "all four Device pages settle together");
    cache.release(batch, BTC_HOST_POOL, 4);
    const auto local = cache.match(3, keys, BTC_OK, false);
    check(btc_plan_get(local.get()).ready_tokens == 4, "successful migration leaves only Device as the serving tier");
    cache.close();
}

void shared_pool_uses_peer_victims_and_keeps_the_active_host_prefix() {
    Fixture cache(6, {{0, BTC_FULL, 1, 0, 1, nullptr, 0, 0}, {1, BTC_FULL, 1, 0, 1, nullptr, 0, 0}}, false);
    cache.resident("prefix", 1);
    for (uint64_t i = 2; i <= 5; ++i) {
        cache.resident("peer-" + std::to_string(i), i, 1);
    }
    const uint32_t group = 0;
    const std::initializer_list<std::string_view> keys{"prefix", "k1", "k2", "k3", "k4"};
    cache.match(1, keys, BTC_PENDING, true, SIZE_MAX, &group);
    cache.replyToQuery(4);
    auto batch = cache.poll();
    const auto& spill = Fixture::only(batch, BTC_WORK_HOST_TO_REMOTE, 3);
    for (size_t i = 0; i < spill.page_count; ++i) {
        check(spill.pages[i].position.group == 1, "foreground cannot evict its active Host prefix");
    }
    cache.finish(spill);
    batch = cache.poll();
    cache.finish(Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 4));
    const auto plan = cache.pollMatch(1);
    check(btc_plan_get(plan.get()).recoverable_tokens == 5, "peer Host slots extend the protected local prefix");
    cache.close();
}

void admission_protects_device_and_host_until_bind_or_cancel() {
    Fixture cache(2);
    const btc_page device{1, 1, 1, 1};
    const btc_bytes prefix[]{bytes("device")};
    const btc_binding ready{{0, 1}, &device, 1};
    check(btc_publish(cache.handle, {prefix, 1}, 1, &ready, 1) == BTC_OK, "publish Device prefix");
    cache.residentPath({"device", "host"}, 2);

    const auto pressure = [&] {
        check(btc_reclaim(cache.handle, device.pool, 1, &device, 1) == BTC_OK, "apply Device allocation pressure");
        check(btc_reclaim_local(cache.handle, BTC_HOST_POOL, 0, 1) == BTC_OK, "apply Host pressure");
    };
    std::string remote_key = "remote";
    const auto admit = [&](uint64_t request) {
        const std::array path{bytes("device"), bytes("host"), bytes(remote_key), bytes("beyond-token-budget")};
        const btc_limits limits{path.size(), nullptr, 0, nullptr, 0, SIZE_MAX, 1};
        btc_plan* plan = nullptr;
        check(btc_match_capped(cache.handle, request, {path.data(), path.size()}, &limits, 2, &plan) == BTC_PENDING && !plan,
              "admit a two-token suffix relative to the Device hit");
    };
    cache.pollMatch(10, BTC_RETRY);
    admit(10);
    admit(11);
    remote_key.front() = 'x';
    pressure();
    cache.pollMatch(11, BTC_PENDING);
    cache.replyToQuery(1);

    auto batch = cache.poll();
    const auto& read = Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 1);
    check(read.pages[0].position.end_token == 3, "read only the missing tail");
    cache.host(read.pages[0].position, read.pages[0].target[0]) = 3;
    cache.finish(read);

    check(btc_cancel(cache.handle, 10) == BTC_OK, "detach one waiter after the read settles");
    cache.pollMatch(10, BTC_RETRY);
    pressure();
    check(btc_batch_get(cache.poll().get()).work_count == 0,
          "the surviving admission protects Device and both Host rows before any final plan is polled");
    const auto plan = cache.pollMatch(11);
    const auto view = btc_plan_get(plan.get());
    check(view.ready_tokens == 1 && view.host_tokens == 3 && view.recoverable_tokens == 3 && view.page_count == 3
              && view.pages[0].state == BTC_PAGE_READY && view.pages[0].page_count == 1
              && view.pages[0].pages[0].hold == device.hold
              && view.pages[1].route == BTC_WORK_HOST_TO_DEVICE && view.pages[2].route == BTC_WORK_HOST_TO_DEVICE,
          "final plan retains the exact original Device and Host matches");
    cache.pollMatch(11, BTC_RETRY);
    pressure();
    check(btc_batch_get(cache.poll().get()).work_count == 0, "final plan keeps its pages until bind");

    // Simulate the caller failing to allocate either Device destination.
    check(btc_cancel(cache.handle, 11) == BTC_OK, "cancel an offered match when Device space cannot be reserved");
    cache.pollMatch(11, BTC_RETRY);
    const btc_page targets[]{{1, 3, 1, 3}, {1, 4, 1, 4}};
    const btc_binding late[]{{{0, 2}, targets, 1}, {{0, 3}, targets + 1, 1}};
    check(btc_bind(cache.handle, plan.get(), late, 2) == BTC_RETRY, "the canceled plan cannot bind");

    pressure();
    batch = cache.poll();
    check(btc_batch_get(batch.get()).work_count == 2, "cancellation makes both tiers available to pressure");
    const auto& device_release = Fixture::find(batch, BTC_WORK_RELEASE);
    check(device_release.page_count == 1 && device_release.pages[0].source[0].hold == device.hold,
          "retire the original Device hold exactly once");
    cache.finish(device_release);
    const auto& tail = Fixture::find(batch, BTC_WORK_HOST_TO_REMOTE);
    check(tail.page_count == 1 && tail.pages[0].position.end_token == 3, "retire the warmed Host tail");
    cache.finish(tail);
    cache.release(cache.poll(), BTC_HOST_POOL, 1);

    check(btc_reclaim_local(cache.handle, BTC_HOST_POOL, 0, 1) == BTC_OK, "reclaim the original Host prefix");
    batch = cache.poll();
    const auto& old = Fixture::only(batch, BTC_WORK_HOST_TO_REMOTE, 1);
    check(old.pages[0].position.end_token == 2 && cache.host(old.pages[0].position, old.pages[0].source[0]) == 2,
          "canceled admission no longer pins the original Host row");
    cache.finish(old);
    cache.release(cache.poll(), BTC_HOST_POOL, 1);

    const auto retry = cache.match(11, {"device", "host", "remote"}, BTC_OK, false);
    check(btc_plan_get(retry.get()).recoverable_tokens == 0, "reuse the request ID with a fresh admission");
    cache.close();
}

void completed_join_preserves_the_selected_device_target() {
    Fixture cache;
    cache.resident("head", 1);
    auto owner = cache.match(5, {"head"}, BTC_OK, false);
    const btc_page head{1, 8, 1, 8};
    const btc_binding load_head{{0, 1}, &head, 1};
    check(btc_bind(cache.handle, owner.get(), &load_head, 1) == BTC_WAITING, "start the original Host load");
    auto batch = cache.poll();
    const auto loading = Fixture::only(batch, BTC_WORK_HOST_TO_DEVICE, 1).id;
    check(btc_accept(cache.handle, loading, 0) == BTC_OK, "claim the first Host load before admitting its waiter");

    cache.match(6, {"head", "tail"}, BTC_PENDING);
    batch = cache.poll();
    const auto& query = Fixture::find(batch, BTC_WORK_REMOTE_QUERY);
    check(query.page_count == 1 && query.pages[0].position.end_token == 2, "query only the remote tail");
    cache.finish(query, {{{0, 2}, bytes("remote tail")}});
    batch = cache.poll();
    const auto& warming = Fixture::find(batch, BTC_WORK_REMOTE_TO_HOST);
    check(warming.page_count == 1 && warming.pages[0].position.end_token == 2, "read only the remote tail");
    cache.complete(loading, 0, BTC_SUCCESS, true, false);
    cache.finish(warming);

    const auto waiter = cache.pollMatch(6);
    const auto view = btc_plan_get(waiter.get());
    check(view.recoverable_tokens == 2 && view.page_count == 2 && view.pages[0].state == BTC_PAGE_READY
              && view.pages[0].page_count == 1 && view.pages[0].pages[0].hold == head.hold
              && view.pages[1].state == BTC_PAGE_LOAD && view.pages[1].route == BTC_WORK_HOST_TO_DEVICE,
          "the waiter retains the exact completed JOIN and still needs one allocator target");
    const btc_page tail{1, 9, 1, 9};
    const btc_binding load_tail{{0, 2}, &tail, 1};
    check(btc_bind(cache.handle, waiter.get(), &load_tail, 1) == BTC_WAITING, "bind only the tail");
    batch = cache.poll();
    const auto& load = Fixture::find(batch, BTC_WORK_HOST_TO_DEVICE);
    check(load.page_count == 1 && load.pages[0].position.end_token == 2, "the completed JOIN is never copied again");
    cache.finish(load);
    cache.close();
}

void admitted_host_source_survives_inflight_writeback() {
    Fixture cache(2);
    cache.resident("head", 1);
    check(btc_reclaim_local(cache.handle, BTC_HOST_POOL, 0, 1) == BTC_OK, "start a Host writeback before admission");
    auto batch = cache.poll();
    const auto& writeback = Fixture::only(batch, BTC_WORK_HOST_TO_REMOTE, 1);
    const btc_page source = writeback.pages[0].source[0];
    const auto in_flight = writeback.id;
    cache.match(7, {"head", "tail"}, BTC_PENDING);
    batch = cache.poll();
    const auto& query = Fixture::find(batch, BTC_WORK_REMOTE_QUERY);
    check(query.page_count == 1 && query.pages[0].position.end_token == 2, "retain the in-flight Host prefix");
    cache.finish(query, {{{0, 2}, bytes("remote tail")}});

    cache.complete(in_flight, 4, BTC_SUCCESS, true, true);
    batch = cache.poll();
    cache.finish(Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 1));
    const auto plan = cache.pollMatch(7);
    const auto view = btc_plan_get(plan.get());
    check(view.recoverable_tokens == 2 && view.page_count == 2 && view.pages[0].state == BTC_PAGE_LOAD
              && view.pages[0].page_count == 1
              && view.pages[0].pages[0].slot == source.slot && view.pages[0].pages[0].generation == source.generation
              && cache.host(view.pages[0].position, view.pages[0].pages[0]) == 1,
          "a later writeback receipt cannot remove or replace an admitted Host source");
    cache.close();
}

void chained_full_victims_continue_after_competing_admission() {
    Fixture cache(6, {{0, BTC_FULL, 1, 0, 1, nullptr, 0, 0}}, false);
    std::vector<std::string_view> path;
    for (const auto key : {"chain-1", "chain-2", "chain-3", "chain-4", "chain-5"}) {
        path.push_back(key);
        cache.residentPath(path, path.size());
    }
    const std::initializer_list<std::string_view> keys{"k1", "k2", "k3", "k4"};
    cache.match(1, keys, BTC_PENDING);
    cache.replyToQuery(4);
    Plan competitor;
    for (size_t depth = 5; depth >= 2; --depth) {
        const auto batch = cache.poll();
        const auto& spill = Fixture::only(batch, BTC_WORK_HOST_TO_REMOTE, 1);
        check(spill.pages[0].position.end_token == depth, "FULL eviction exposes one new leaf per committed write");
        cache.finish(spill);
        if (depth == 5) {
            // A normal demotion uses one free slot while the next leaf write
            // is in flight. Its pending load keeps that slot active, so the
            // cold read must obtain one more slot from the FULL chain.
            cache.residentPath({"competitor"}, 6, 0, true);
            competitor = cache.match(99, {"competitor"}, BTC_OK, false);
            check(btc_plan_get(competitor.get()).recoverable_tokens == 1, "competitor owns an active Host load");
        }
    }
    const auto batch = cache.poll();
    cache.finish(Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 4));
    check(btc_plan_get(cache.pollMatch(1).get()).recoverable_tokens == 4,
          "foreground waits for the complete batch despite a competing allocation");
    cache.close();
}

void writeback_failure_closes_wait_without_reusing_unsafe_slots() {
    for (const bool safe : {false, true}) {
        Fixture cache;
        cache.fillHost();
        const std::initializer_list<std::string_view> keys{"k1", "k2", "k3", "k4"};
        cache.match(1, keys, BTC_PENDING);
        cache.replyToQuery(4);
        auto batch = cache.poll();
        const auto& spill = Fixture::only(batch, BTC_WORK_HOST_TO_REMOTE, 3);
        const auto operation = spill.id;
        cache.complete(operation, 4, safe ? BTC_FAILED : BTC_TIMEOUT, safe, false);
        batch = cache.poll();
        check(cache.event(batch, 1, BTC_EVENT_PROGRESS), "foreground waiter finishes on failed or uncertain write");
        const auto view = btc_batch_get(batch.get());
        check(view.work_count == (safe ? 0u : 1u), "only the uncertain write remains owned");
        if (!safe) {
            check(view.work[0].id.operation == operation.operation
                      && btc_drain(cache.handle) == BTC_PENDING,
                  "unknown ownership keeps the original operation and blocks close");
            cache.complete(operation, 4, BTC_FAILED, true, false);
        } else {
            const auto fallback = cache.pollMatch(1);
            check(btc_plan_get(fallback.get()).recoverable_tokens == 0, "failed writeback falls back without a second query");
            const auto original = cache.match(2, {"old-1"}, BTC_OK, false);
            check(btc_plan_get(original.get()).recoverable_tokens == 1, "failed writeback preserves original Host data");
        }
        cache.close();
    }
}

void cancelled_read_cannot_notify_a_reused_request_id() {
    Fixture cache;
    const btc_page resident{1, 9, 1, 9};
    const btc_bytes stable[]{bytes("ready")};
    const btc_binding ready{{0, 1}, &resident, 1};
    check(btc_publish(cache.handle, {stable, 1}, 1, &ready, 1) == BTC_OK, "publish an unrelated READY page");
    const auto old_ready = cache.match(7, {"ready"}, BTC_OK, false);
    check(btc_plan_get(old_ready.get()).ready_tokens == 1, "the caller still owns a delivered READY plan");
    cache.match(7, {"old"}, BTC_PENDING);
    check(btc_bind(cache.handle, old_ready.get(), nullptr, 0) == BTC_RETRY,
          "a previously delivered plan cannot bind over a new pending admission with the same ID");
    cache.pollMatch(7, BTC_PENDING);
    cache.replyToQuery(1);
    auto batch = cache.poll();
    const auto old = Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 1).id;
    const btc_bytes same_key[]{bytes("old")};
    const btc_limits limits{1, nullptr, 0, nullptr, 0, SIZE_MAX, true};
    btc_plan* replacement = nullptr;
    check(btc_match_capped(cache.handle, 7, {same_key, 1}, &limits, 1, &replacement) == BTC_PENDING && !replacement,
          "a changed load budget replaces the old admission even when its effective lookup keys are identical");
    batch = cache.poll();
    const auto query = Fixture::find(batch, BTC_WORK_REMOTE_QUERY).id;
    const auto delivered = btc_batch_get(batch.get());
    check(cache.event(batch, 7, BTC_EVENT_CANCELLED) && delivered.event_count > 0,
          "the first attempt reported cancellation");
    check(btc_ack_events(cache.handle, delivered.events[delivered.event_count - 1].cursor) == BTC_OK,
          "acknowledge previously delivered events before checking the replacement");
    cache.complete(old, 4, BTC_TIMEOUT, false, false);
    cache.pollMatch(7, BTC_PENDING);
    batch = cache.poll();
    check(!cache.event(batch, 7, BTC_EVENT_PROGRESS), "late old timeout cannot finish the new waiter");
    cache.complete(old, 4, BTC_FAILED, true, false);
    batch = cache.poll();
    const auto& release = Fixture::find(batch, BTC_WORK_RELEASE);
    check(release.page_count == 1 && release.pages[0].source[0].pool == BTC_HOST_POOL,
          "late safe receipt retires only the old Host destination");
    cache.finish(release);
    cache.complete(query, 4, BTC_SUCCESS, true, false, {{{0, 1}, bytes("new replica")}});
    batch = cache.poll();
    cache.finish(Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 1));
    check(btc_plan_get(cache.pollMatch(7).get()).recoverable_tokens == 1,
          "new request with the same id completes independently");
    cache.close();
}

void elapsed_deadline_releases_the_waiter_before_any_write_receipt() {
    Fixture cache;
    cache.fillHost();
    const std::initializer_list<std::string_view> keys{"k1", "k2", "k3", "k4"};
    cache.match(1, keys, BTC_PENDING);
    cache.replyToQuery(4);
    const auto scheduled = cache.poll();
    const auto write = Fixture::only(scheduled, BTC_WORK_HOST_TO_REMOTE, 3).id;
    // The public C ABI uses the native default 10-second Host deadline.
    std::this_thread::sleep_for(std::chrono::milliseconds(10100));
    const auto expired = cache.poll();
    check(cache.event(expired, 1, BTC_EVENT_PROGRESS)
              && Fixture::only(expired, BTC_WORK_HOST_TO_REMOTE, 3).id.operation == write.operation,
          "elapsed time releases the foreground waiter while the writer still owns its source");
    check(btc_plan_get(cache.pollMatch(1).get()).recoverable_tokens == 0,
          "a timed-out cold match falls back without another remote query");
    check(btc_drain(cache.handle) == BTC_PENDING, "the actual writer still prevents shutdown");
    cache.complete(write, 4, BTC_FAILED, true, false);
    cache.close();
}

void shorten_to_the_largest_legal_prefix() {
    Fixture cache(5, {{0, BTC_FULL, 1, 0, 1, nullptr, 0, 0},
                      {1, BTC_LINEAR, 2, 0, 1, nullptr, 0, 0},
                      {2, BTC_SWA, 1, 2, 1, nullptr, 0, 0}}, false);
    const std::initializer_list<std::string_view> keys{"k1", "k2", "k3", "k4"};
    cache.match(1, keys, BTC_PENDING);
    cache.replyToQuery(10);
    const auto batch = cache.poll();
    const auto& read = Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 5);
    for (size_t i = 0; i < read.page_count; ++i) {
        check(read.pages[i].position.end_token <= 2, "no page beyond the shortened legal endpoint is read");
    }
    cache.finish(read);
    const auto plan = cache.pollMatch(1);
    check(btc_plan_get(plan.get()).recoverable_tokens == 2, "FULL, LINEAR and SWA agree on the largest fitting boundary");
    cache.close();
}

void capped_swa_reports_the_selected_host_endpoint() {
    Fixture cache(4, {{0, BTC_SWA, 1, 2, 1, nullptr, 0, 0}}, false);
    const std::array keys{bytes("k1"), bytes("k2"), bytes("k3"), bytes("k4")};
    std::vector<std::string_view> path;
    for (const auto key : {"k1", "k2", "k3", "k4"}) {
        path.push_back(key);
        cache.residentPath(path, path.size());
    }
    const btc_limits limits{keys.size(), nullptr, 0, nullptr, 0, SIZE_MAX, 0};
    btc_plan* raw = nullptr;
    check(btc_match_capped(cache.handle, 1, {keys.data(), keys.size()}, &limits, 2, &raw) == BTC_OK && raw,
          "select the capped Host window");
    const Plan plan(raw);
    const auto view = btc_plan_get(plan.get());
    check(view.ready_tokens == 0 && view.host_tokens == 2 && view.recoverable_tokens == 2 && view.page_count == 2,
          "report Host coverage for the capped window instead of the original four-token window");
    for (size_t i = 0; i < view.page_count; ++i) {
        const auto& page = view.pages[i];
        check(page.route == BTC_WORK_HOST_TO_DEVICE && page.position.end_token == i + 1
                  && page.page_count == 1 && cache.host(page.position, page.pages[0]) == i + 1,
              "the capped window uses the original first two Host pages");
    }
    cache.close();
}

using Position = std::pair<uint32_t, uint64_t>;
using TargetPages = std::map<Position, btc_page>;
using GroupOutput = std::array<std::array<uint64_t, 3>, 2>;

Position position(btc_position page) {
    return {page.group, page.end_token};
}

enum class SplitResult {
    RemoteSuccess, RemoteFirst, RemoteFailsFirst, RemoteFailsLast, RemoteUnsafe, RemoteCopyFailure, LocalFailure
};

struct SplitFixture {
    Fixture cache{10, {{0, BTC_FULL, 1, 0, 1, nullptr, 0, 0},
                       {1, BTC_LINEAR, 1, 0, 1, nullptr, 0, 0},
                       {2, BTC_SWA, 1, 2, 1, nullptr, 0, 0}}, true, false, {0, 1}};
    const std::array<btc_bytes, 4> keys{bytes("d"), bytes("h"), bytes("r3"), bytes("r4")};
    const std::set<Position> local{{0, 2}, {1, 2}, {2, 2}};
    const std::set<Position> remote{{0, 3}, {0, 4}, {1, 4}, {2, 3}, {2, 4}};
    const std::set<Position> host_plan{{0, 1}, {0, 2}, {1, 2}, {2, 1}, {2, 2}};
    const std::set<Position> remote_plan{{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 4}, {2, 3}, {2, 4}};
    TargetPages targets;
    TargetPages staging;
    std::vector<btc_binding> device_prefix;
    std::array<std::map<uint64_t, uint8_t>, 2> device_bytes;
    std::map<uint64_t, std::map<uint64_t, uint8_t>> copy_bytes;

    SplitFixture() {
        for (uint32_t group = 0; group < 3; ++group) {
            cache.publishPath({"d"}, group + 1, group);
        }
        for (uint32_t group = 0; group < 3; ++group) {
            cache.residentPath({"d", "h"}, payload({group, 2}), group);
        }
        uint64_t next = 101;
        for (const auto* set : {&local, &remote}) {
            for (const auto& key : *set) {
                targets.emplace(key, btc_page{1, next, 1, next});
                ++next;
            }
        }
        for (uint32_t group = 0; group < 3; ++group) {
            const uint64_t slot = group + 1;
            const auto target = targets.emplace(Position{group, 1}, btc_page{1, slot, 1, slot});
            device_prefix.push_back({{group, 1}, &target.first->second, 1});
            for (auto& rank : device_bytes) {
                rank[slot] = payload({group, 1});
            }
        }
    }

    static uint8_t payload(Position key) {
        return static_cast<uint8_t>(16 + key.first * 8 + key.second);
    }

    void admit(uint64_t request) const {
        const uint64_t boundaries[]{1, 2, 4};
        const btc_limits limits{keys.size(), nullptr, 0, boundaries, 3, SIZE_MAX, 1};
        btc_plan* raw = nullptr;
        check(btc_match_overlap(cache.handle, request, {keys.data(), keys.size()}, &limits, UINT64_MAX, &raw)
                  == BTC_PENDING && !raw,
              "one split match waits only for the remote directory and a Host reservation");
    }

    btc_operation startRead(uint64_t request) {
        cache.pollMatch(request, BTC_PENDING);
        auto batch = cache.poll();
        const auto view = btc_batch_get(batch.get());
        check(view.work_count == 1 && view.work[0].kind == BTC_WORK_REMOTE_QUERY, "all waiters share one directory query");
        const auto& query = view.work[0];
        std::vector<btc_remote_object> objects;
        for (size_t i = 0; i < query.page_count; ++i) {
            if (remote.count(position(query.pages[i].position))) {
                objects.push_back({query.pages[i].position, bytes("committed source")});
            }
        }
        check(objects.size() == remote.size(), "remote lookup covers Full, Linear and SWA positions");
        cache.finish(query, objects);
        batch = cache.poll();
        const auto& read = Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, remote.size());
        check(cache.event(batch, request, BTC_EVENT_PROGRESS), "the uncompleted read publishes a plan-ready notification");
        check(btc_accept(cache.handle, read.id, 4) == BTC_OK, "start the remote read but withhold its completion");
        for (size_t i = 0; i < read.page_count; ++i) {
            const auto& page = read.pages[i];
            const auto key = position(page.position);
            check(page.target_count == 1 && page.target[0].pool == BTC_HOST_POOL && remote.count(key),
                  "reserve the exact remote Host staging rows");
            check(staging.emplace(key, page.target[0]).second, "one Host destination per remote position");
        }
        return read.id;
    }

    Plan takePlan(uint64_t request) const {
        auto plan = cache.pollMatch(request);
        const auto view = btc_plan_get(plan.get());
        check(btc_plan_is_split(plan.get()) && view.ready_tokens == 1 && view.host_tokens == 2
                  && view.recoverable_tokens == 4,
              "the early plan distinguishes Device, fallback and remote endpoints");
        size_t host_count = 0;
        const auto* host_pages = btc_plan_host_pages(plan.get(), &host_count);
        std::set<Position> fallback;
        for (size_t i = 0; i < host_count; ++i) {
            fallback.insert(position(host_pages[i].position));
        }
        check(host_count == host_plan.size() && fallback == host_plan,
              "the fallback retains its own Linear checkpoint and SWA window");
        std::set<Position> full;
        for (size_t i = 0; i < view.page_count; ++i) {
            const auto& page = view.pages[i];
            const auto key = position(page.position);
            full.insert(key);
            if (remote.count(key)) {
                const auto& slot = staging.at(key);
                check(page.state == BTC_PAGE_LOAD && page.route == BTC_WORK_HOST_TO_DEVICE && page.page_count == 1
                          && page.pages[0].pool == BTC_HOST_POOL && page.pages[0].slot == slot.slot
                          && page.pages[0].generation == slot.generation,
                      "provisional loads carry exactly the reserved Remote-to-Host destination");
            }
        }
        check(view.page_count == remote_plan.size() && full == remote_plan, "the remote plan has the exact group rows");
        cache.pollMatch(request, BTC_RETRY);
        return plan;
    }

    std::vector<btc_binding> bindings(const std::set<Position>& positions) const {
        return bindings(positions, targets);
    }

    static std::vector<btc_binding> bindings(const std::set<Position>& positions, const TargetPages& target_pages) {
        std::vector<btc_binding> result;
        result.reserve(positions.size());
        for (auto key : positions) {
            result.push_back({{key.first, key.second}, &target_pages.at(key), 1});
        }
        return result;
    }

    void bind(Plan& plan, bool split) const {
        bind(plan, split, targets);
    }

    void bind(Plan& plan, bool split, const TargetPages& target_pages) const {
        auto positions = local;
        if (split) {
            positions.insert(remote.begin(), remote.end());
        }
        const auto rows = bindings(positions, target_pages);
        check(btc_bind(cache.handle, plan.get(), rows.data(), rows.size()) == BTC_WAITING,
              "bind exactly once with distinct load positions from both plans");
        plan.reset();
    }

    std::vector<btc_operation> copies(const Batch& batch, const std::set<Position>& expected) {
        return copies(batch, expected, targets, 0);
    }

    std::vector<btc_operation> copies(const Batch& batch, const std::set<Position>& expected,
                                      const TargetPages& target_pages, uint64_t request) {
        const auto view = btc_batch_get(batch.get());
        std::vector<btc_operation> copies;
        std::set<Position> seen;
        for (size_t i = 0; i < view.work_count; ++i) {
            const auto& op = view.work[i];
            if (op.kind != BTC_WORK_HOST_TO_DEVICE || (request != 0 && op.request != request)) {
                continue;
            }
            const std::array<uint32_t, 2> ranks{0, 1};
            check(op.participant_count == ranks.size()
                      && std::is_permutation(ranks.begin(), ranks.end(), op.participants),
                  "both Device ranks must complete a copy");
            copies.push_back(op.id);
            for (size_t row = 0; row < op.page_count; ++row) {
                const auto& page = op.pages[row];
                const auto key = position(page.position);
                check(expected.count(key) && seen.insert(key).second,
                      "each phase copies only the expected unique positions");
                check(page.target_count == 1 && page.target[0].hold == target_pages.at(key).hold && page.source_count == 1,
                      "the transfer names the exact source tier and reserved Device target");
                const auto source_byte = cache.host(page.position, page.source[0]);
                check(source_byte == payload(key),
                      "copy from the correct physical Host bytes to the reserved Device target");
                copy_bytes[op.id.operation][page.target[0].hold] = source_byte;
                if (remote.count(key)) {
                    check(page.source[0].slot == staging.at(key).slot
                              && page.source[0].generation == staging.at(key).generation,
                          "Phase B reads the actual safely completed Host staging slot");
                }
            }
        }
        check(seen == expected, "dispatch exactly the required phase rows");
        return copies;
    }

    void prove(const std::vector<btc_operation>& copies, uint32_t rank, btc_result result = BTC_SUCCESS) {
        for (auto op : copies) {
            if (result == BTC_SUCCESS) {
                for (const auto& [target, value] : copy_bytes.at(op.operation)) {
                    device_bytes.at(rank)[target] = value;
                }
            }
            cache.complete(op, rank, result, true, false);
        }
    }

    GroupOutput hostOutput() const {
        // A byte-level stand-in, independent of any model. Full consumes every
        // prefix row, Linear only its checkpoint, and SWA both window rows.
        GroupOutput output{};
        for (size_t rank = 0; rank < device_bytes.size(); ++rank) {
            for (const auto& key : host_plan) {
                auto& value = output[rank][key.first];
                value = value * 31 + device_bytes[rank].at(targets.at(key).hold);
            }
        }
        return output;
    }

    void fillRead() {
        for (const auto& [key, page] : staging) {
            cache.host({key.first, key.second}, page) = payload(key);
        }
    }

    void terminal(const Batch& batch, uint64_t request, btc_event_kind kind = 0, uint64_t tokens = 0) const {
        const auto view = btc_batch_get(batch.get());
        size_t count = 0;
        for (size_t i = 0; i < view.event_count; ++i) {
            const auto& event = view.events[i];
            if (event.request == request && event.kind != BTC_EVENT_PROGRESS) {
                check(event.kind == kind && event.tokens == tokens, "only the proven boundary is reported");
                ++count;
            }
        }
        check(count == static_cast<size_t>(kind != 0), "publish a single terminal event after its prerequisites");
    }

    void ack(const Batch& batch) const {
        const auto view = btc_batch_get(batch.get());
        if (view.event_count != 0) {
            check(btc_ack_events(cache.handle, view.events[view.event_count - 1].cursor) == BTC_OK, "acknowledge events");
        }
    }

    void installed(const std::vector<btc_binding>& rows, bool expected) const {
        std::vector<uint8_t> flags(rows.size());
        check(btc_installed_device_pages(cache.handle, {keys.data(), keys.size()}, rows.data(), rows.size(), flags.data())
                  == BTC_OK && std::all_of(flags.begin(), flags.end(), [=](uint8_t flag) { return flag == expected; }),
              "verify exact installed Device groups, positions and allocation generations");
    }

    void checkRemoteHostSafety(const Batch& batch, bool releasable) const {
        const auto view = btc_batch_get(batch.get());
        size_t released = 0;
        for (size_t i = 0; i < view.work_count; ++i) {
            const auto& work = view.work[i];
            if (work.kind != BTC_WORK_RELEASE) {
                continue;
            }
            for (size_t p = 0; p < work.page_count; ++p) {
                const auto& page = work.pages[p].source[0];
                if (page.pool == BTC_HOST_POOL && std::any_of(staging.begin(), staging.end(), [&](const auto& entry) {
                        return entry.second.slot == page.slot && entry.second.generation == page.generation;
                    })) {
                    ++released;
                }
            }
        }
        check(released == (releasable ? remote.size() : 0), "only a safe receipt can release remote Host generations");
    }
};

GroupOutput direct_host_output() {
    SplitFixture baseline;
    auto plan = baseline.cache.match(3, {"d", "h"}, BTC_OK, false);
    const auto view = btc_plan_get(plan.get());
    std::set<Position> actual;
    for (size_t i = 0; i < view.page_count; ++i) {
        actual.insert(position(view.pages[i].position));
    }
    check(view.recoverable_tokens == 2 && actual == baseline.host_plan, "direct Host hit uses the mixed-group rows");
    baseline.bind(plan, false);
    const auto local = baseline.copies(baseline.cache.poll(), baseline.local);
    baseline.prove(local, 0);
    baseline.prove(local, 1);
    baseline.terminal(baseline.cache.poll(), 3, BTC_EVENT_READY, 2);
    const auto output = baseline.hostOutput();
    const std::array<uint64_t, 3> expected{545, 26, 1057};
    check(output[0] == expected && output[1] == expected, "the three group rules give distinct known byte digests");
    baseline.cache.close();
    return output;
}

void overlapped_copies_settle_one_verified_boundary(SplitResult result) {
    SplitFixture split;
    split.admit(1);
    // The same read stays alive when one of its offered waiters cancels.
    if (result == SplitResult::RemoteSuccess) {
        split.admit(2);
    }
    const auto read = split.startRead(1);
    if (result == SplitResult::RemoteSuccess) {
        const auto other = split.takePlan(2);
        check(btc_cancel(split.cache.handle, 2) == BTC_OK, "cancel one early plan without canceling the shared read");
    }
    auto plan = split.takePlan(1);
    split.bind(plan, true);
    auto batch = split.cache.poll();
    const auto local = split.copies(batch, split.local);
    check(Fixture::find(batch, BTC_WORK_REMOTE_TO_HOST).id.operation == read.operation,
          "Phase A was dispatched while the original Phase B read remained incomplete");
    split.terminal(batch, 1);

    if (result == SplitResult::RemoteFailsFirst) {
        split.cache.complete(read, 4, BTC_FAILED, true, false);
        split.terminal(split.cache.poll(), 1);
    }
    if (result == SplitResult::RemoteFirst) {
        split.fillRead();
        split.cache.complete(read, 4, BTC_SUCCESS, true, false);
        batch = split.cache.poll();
        auto union_rows = split.local;
        union_rows.insert(split.remote.begin(), split.remote.end());
        auto in_flight = split.copies(batch, union_rows);
        in_flight.erase(std::remove_if(in_flight.begin(), in_flight.end(), [&](auto op) {
            return std::any_of(local.begin(), local.end(), [&](auto earlier) { return earlier.operation == op.operation; });
        }), in_flight.end());
        check(!in_flight.empty(), "Phase B starts as soon as the remote read is safe, before either A rank finishes");
        split.prove(in_flight, 0);
        split.prove(in_flight, 1);
        split.terminal(split.cache.poll(), 1);
    }
    const bool local_ok = result != SplitResult::LocalFailure;
    split.prove(local, 0, local_ok ? BTC_SUCCESS : BTC_FAILED);
    if (local_ok) {
        split.terminal(split.cache.poll(), 1);
    }
    split.prove(local, 1);
    if (result == SplitResult::RemoteSuccess || result == SplitResult::RemoteFailsLast
        || result == SplitResult::RemoteUnsafe || result == SplitResult::RemoteCopyFailure) {
        batch = split.cache.poll();
        split.terminal(batch, 1);
        split.copies(batch, {});
    }

    if (result == SplitResult::RemoteSuccess || result == SplitResult::RemoteCopyFailure) {
        split.fillRead();
        split.cache.complete(read, 4, BTC_SUCCESS, true, false);
        batch = split.cache.poll();
        const auto remote = split.copies(batch, split.remote);
        split.terminal(batch, 1);
        const bool remote_copy_ok = result != SplitResult::RemoteCopyFailure;
        split.prove(remote, 0, remote_copy_ok ? BTC_SUCCESS : BTC_FAILED);
        if (remote_copy_ok) {
            split.terminal(split.cache.poll(), 1);
        }
        split.prove(remote, 1);
    } else if (result == SplitResult::RemoteUnsafe) {
        split.cache.complete(read, 4, BTC_TIMEOUT, false, false);
    } else if (result == SplitResult::RemoteFailsLast || result == SplitResult::LocalFailure) {
        split.cache.complete(read, 4, BTC_FAILED, true, false);
    }

    batch = split.cache.poll();
    const bool remote_ok = result == SplitResult::RemoteSuccess || result == SplitResult::RemoteFirst;
    const uint64_t endpoint = remote_ok ? 4 : local_ok ? 2 : 1;
    split.terminal(batch, 1, BTC_EVENT_READY, endpoint);
    split.copies(batch, {});
    split.installed(split.device_prefix, true);
    split.installed(split.bindings(split.local), local_ok);
    if (result != SplitResult::RemoteFirst) {
        split.installed(split.bindings(split.remote), remote_ok);
    }
    if (result == SplitResult::RemoteFailsFirst || result == SplitResult::RemoteFailsLast) {
        static const auto expected = direct_host_output();
        check(split.hostOutput() == expected,
              "both failure orders produce the same Full, Linear and SWA byte digests as the direct Host plan");
    }
    split.ack(batch);
    if (result == SplitResult::RemoteUnsafe) {
        split.checkRemoteHostSafety(batch, false);
        split.cache.complete(read, 4, BTC_FAILED, true, false);
        batch = split.cache.poll();
        split.checkRemoteHostSafety(batch, true);
        split.copies(batch, {});
    }
    split.terminal(split.cache.poll(), 1);
    split.cache.close();
}

void overlap_can_use_the_same_local_admission(bool allocation_shortage) {
    SplitFixture split;
    split.admit(1);
    btc_operation read{};
    const auto rows = split.bindings(split.local);
    Plan fallback;
    if (allocation_shortage) {
        read = split.startRead(1);
        const auto original = split.takePlan(1);
        btc_plan* raw = nullptr;
        check(btc_plan_use_local(split.cache.handle, original.get(), &raw) == BTC_OK && raw,
              "when Device capacity cannot fit the union, preserve the original local admission");
        fallback.reset(raw);
        check(btc_bind(split.cache.handle, original.get(), rows.data(), rows.size()) == BTC_RETRY,
              "the superseded provisional plan cannot bind");
    } else {
        const auto batch = split.cache.poll();
        const auto& query = Fixture::find(batch, BTC_WORK_REMOTE_QUERY);
        split.cache.complete(query.id, 4, BTC_FAILED, true, false);
        fallback = split.cache.pollMatch(1);
    }
    const auto view = btc_plan_get(fallback.get());
    check(!btc_plan_is_split(fallback.get()) && view.request == 1 && view.recoverable_tokens == 2,
          "downgrade or failed directory lookup selects the original Host endpoint for the same request");
    split.bind(fallback, false);
    auto batch = split.cache.poll();
    const auto local = split.copies(batch, split.local);
    split.prove(local, 0);
    for (auto op : local) {
        check(btc_accept(split.cache.handle, op, 1) == BTC_OK, "the second Device rank may still write");
    }
    split.terminal(split.cache.poll(), 1);
    split.prove(local, 1);
    batch = split.cache.poll();
    split.terminal(batch, 1, BTC_EVENT_READY, 2);
    split.installed(rows, true);
    split.ack(batch);
    if (allocation_shortage) {
        split.cache.complete(read, 4, BTC_FAILED, true, false);
    }
    batch = split.cache.poll();
    split.terminal(batch, 1);
    split.copies(batch, {});
    split.cache.close();
}

void cancelled_split_keeps_device_targets_until_late_rank_proof() {
    SplitFixture split;
    split.admit(1);
    const auto read = split.startRead(1);
    auto plan = split.takePlan(1);
    split.bind(plan, true);
    auto batch = split.cache.poll();
    const auto local = split.copies(batch, split.local);
    split.prove(local, 0);
    check(btc_cancel(split.cache.handle, 1) == BTC_OK, "cancel while the second rank may still write Phase A");
    batch = split.cache.poll();
    split.terminal(batch, 1, BTC_EVENT_CANCELLED);
    split.ack(batch);

    for (auto op : local) {
        split.cache.complete(op, 1, BTC_TIMEOUT, false, false);
    }
    split.cache.complete(read, 4, BTC_FAILED, true, false);
    const auto localReleased = [&](const Batch& current) {
        const auto view = btc_batch_get(current.get());
        std::set<uint64_t> holds;
        for (size_t i = 0; i < view.work_count; ++i) {
            if (view.work[i].kind != BTC_WORK_RELEASE) {
                continue;
            }
            for (size_t row = 0; row < view.work[i].page_count; ++row) {
                holds.insert(view.work[i].pages[row].source[0].hold);
            }
        }
        return std::count_if(split.local.begin(), split.local.end(), [&](auto key) {
            return holds.count(split.targets.at(key).hold) != 0;
        });
    };
    batch = split.cache.poll();
    split.terminal(batch, 1);
    check(localReleased(batch) == 0, "abandoning the plan cannot release Device destinations an unsafe rank owns");
    split.prove(local, 1, BTC_FAILED);
    batch = split.cache.poll();
    split.copies(batch, {});
    split.terminal(batch, 1);
    check(static_cast<size_t>(localReleased(batch)) == split.local.size(), "late safety proof retires every Phase A target");
    split.installed(split.bindings(split.local), false);
    split.installed(split.bindings(split.remote), false);
    split.cache.close();
}

void shared_remote_read_serves_two_independent_device_bindings() {
    SplitFixture split;
    auto second_targets = split.targets;
    for (auto& [key, page] : second_targets) {
        if (key.second > 1) {
            page.slot += 100;
            page.hold += 100;
        }
    }
    split.admit(1);
    split.admit(2);
    const auto read = split.startRead(1);
    auto first = split.takePlan(1);
    auto second = split.takePlan(2);
    split.bind(first, true);
    split.bind(second, true, second_targets);

    auto batch = split.cache.poll();
    const auto first_local = split.copies(batch, split.local, split.targets, 1);
    const auto second_local = split.copies(batch, split.local, second_targets, 2);
    for (uint32_t rank : {0, 1}) {
        split.prove(first_local, rank);
        split.prove(second_local, rank);
    }
    batch = split.cache.poll();
    const auto& shared = Fixture::find(batch, BTC_WORK_REMOTE_TO_HOST);
    const auto waiting = btc_batch_get(batch.get());
    check(std::count_if(waiting.work, waiting.work + waiting.work_count, [](const auto& op) {
              return op.kind == BTC_WORK_REMOTE_TO_HOST;
          }) == 1,
          "both bindings still depend on one physical Remote-to-Host read");
    check(shared.id.operation == read.operation && shared.page_count == split.remote.size(), "keep the original read");
    split.terminal(batch, 1);
    split.terminal(batch, 2);

    split.fillRead();
    split.cache.complete(read, 4, BTC_SUCCESS, true, false);
    batch = split.cache.poll();
    const auto first_remote = split.copies(batch, split.remote, split.targets, 1);
    const auto second_remote = split.copies(batch, split.remote, second_targets, 2);
    for (uint32_t rank : {0, 1}) {
        split.prove(first_remote, rank);
    }
    batch = split.cache.poll();
    split.terminal(batch, 1, BTC_EVENT_READY, 4);
    split.terminal(batch, 2);
    split.ack(batch);
    for (uint32_t rank : {0, 1}) {
        split.prove(second_remote, rank);
    }
    batch = split.cache.poll();
    split.terminal(batch, 1);
    split.terminal(batch, 2, BTC_EVENT_READY, 4);
    split.cache.close();
}

void remote_plan_uses_a_local_row_beyond_the_missing_full_parent() {
    Fixture cache(4, {{0, BTC_FULL, 1, 0, 1, nullptr, 0, 0}}, false);
    cache.publishPath({"d"}, 1, 0);
    cache.publishPath({"d", "h"}, 2, 0);
    cache.publishPath({"d", "h", "remote"}, 3, 0);
    cache.residentPath({"d", "h", "remote", "local-tail"}, 4);
    const btc_page missing{1, 3, 1, 3};
    check(btc_invalidate(cache.handle, &missing, 1) == BTC_OK, "remove Device row 3 while retaining the Host tail");
    cache.release(cache.poll(), 1, 1);
    cache.residentPath({"d", "h"}, 2);

    const std::array keys{bytes("d"), bytes("h"), bytes("remote"), bytes("local-tail")};
    const btc_limits limits{keys.size(), nullptr, 0, nullptr, 0, SIZE_MAX, 1};
    btc_plan* raw = nullptr;
    check(btc_match_overlap(cache.handle, 1, {keys.data(), keys.size()}, &limits, UINT64_MAX, &raw) == BTC_PENDING
              && !raw,
          "admit one remotely missing parent inside a Full prefix");
    auto batch = cache.poll();
    const auto& query = Fixture::find(batch, BTC_WORK_REMOTE_QUERY);
    cache.finish(query, {{{0, 3}, bytes("remote parent")}});
    batch = cache.poll();
    const auto& read = Fixture::only(batch, BTC_WORK_REMOTE_TO_HOST, 1);
    check(read.pages[0].position.end_token == 3, "read only the missing ancestor");
    const auto pending = read.id;
    check(btc_accept(cache.handle, pending, 4) == BTC_OK, "start the missing parent's remote read");
    cache.host(read.pages[0].position, read.pages[0].target[0]) = 3;
    auto plan = cache.pollMatch(1);
    const auto view = btc_plan_get(plan.get());
    check(btc_plan_is_split(plan.get()) && view.ready_tokens == 1 && view.host_tokens == 2
              && view.recoverable_tokens == 4,
          "the provisional remote endpoint includes the local tail beyond the gap");
    const btc_page targets[]{{1, 21, 1, 21}, {1, 22, 1, 22}, {1, 23, 1, 23}};
    const btc_binding rows[]{{{0, 2}, targets, 1}, {{0, 3}, targets + 1, 1}, {{0, 4}, targets + 2, 1}};
    check(btc_bind(cache.handle, plan.get(), rows, 3) == BTC_WAITING, "bind all three Full destinations once");
    plan.reset();
    batch = cache.poll();
    const auto work = btc_batch_get(batch.get());
    std::set<uint64_t> copied;
    for (size_t i = 0; i < work.work_count; ++i) {
        const auto& transfer = work.work[i];
        if (transfer.kind != BTC_WORK_HOST_TO_DEVICE) {
            continue;
        }
        for (size_t p = 0; p < transfer.page_count; ++p) {
            const auto& page = transfer.pages[p];
            const auto row = page.position.end_token;
            check((row == 2 || row == 4) && copied.insert(row).second && page.target_count == 1
                      && page.target[0].hold == targets[row - 2].hold && page.source_count == 1
                      && cache.host(page.position, page.source[0]) == row,
                  "each Phase A copy moves the correct Host byte to its unique Device destination");
        }
        cache.finish(transfer);
    }
    check(copied == std::set<uint64_t>{2, 4}, "Phase A completes the R-only tail while its Device parent is missing");
    uint8_t installed = 0;
    check(btc_installed_device_pages(cache.handle, {keys.data(), keys.size()}, rows + 2, 1, &installed) == BTC_OK
              && !installed && !cache.event(cache.poll(), 1, BTC_EVENT_READY),
          "the physically completed tail is not yet admissible as a standalone Full cache entry");

    cache.complete(pending, 4, BTC_SUCCESS, true, false);
    batch = cache.poll();
    const auto& parent = Fixture::find(batch, BTC_WORK_HOST_TO_DEVICE);
    check(parent.page_count == 1 && parent.pages[0].position.end_token == 3 && parent.pages[0].target[0].hold == targets[1].hold,
          "Phase B fills only the missing predecessor without copying the tail again");
    cache.finish(parent);
    batch = cache.poll();
    const auto result = btc_batch_get(batch.get());
    size_t completed = 0;
    for (size_t i = 0; i < result.event_count; ++i) {
        const auto& event = result.events[i];
        if (event.request == 1 && event.kind != BTC_EVENT_PROGRESS) {
            check(event.kind == BTC_EVENT_READY && event.tokens == 4, "the proved physical R-only tail remains usable");
            ++completed;
        }
    }
    check(completed == 1, "fill the Full gap and wake the request once at the remote endpoint");
    cache.close();
}

}  // namespace

int main() {
    const auto run = [](const char* name, void (*test)()) {
        case_name = name;
        test();
    };
    run("four pages with one initial slot", four_pages_with_one_initial_slot);
    run("shared pool preserves active Host prefix", shared_pool_uses_peer_victims_and_keeps_the_active_host_prefix);
    run("admission protects Device and Host until bind or cancel", admission_protects_device_and_host_until_bind_or_cancel);
    run("completed JOIN preserves the chosen Device target", completed_join_preserves_the_selected_device_target);
    run("admitted Host source survives in-flight writeback", admitted_host_source_survives_inflight_writeback);
    run("FULL eviction chain under competing admission", chained_full_victims_continue_after_competing_admission);
    run("unsafe and safe writeback failures", writeback_failure_closes_wait_without_reusing_unsafe_slots);
    run("late receipt after request ID reuse", cancelled_read_cannot_notify_a_reused_request_id);
    run("elapsed foreground deadline", elapsed_deadline_releases_the_waiter_before_any_write_receipt);
    run("longest legal FULL/LINEAR/SWA prefix", shorten_to_the_largest_legal_prefix);
    run("capped SWA preserves Host attribution", capped_swa_reports_the_selected_host_endpoint);
    run("overlap succeeds after both Device ranks finish each phase", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::RemoteSuccess);
    });
    run("Phase B can finish first without waking before Phase A", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::RemoteFirst);
    });
    run("remote failure before Phase A waits for Host fallback", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::RemoteFailsFirst);
    });
    run("remote failure after Phase A resumes at Host fallback", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::RemoteFailsLast);
    });
    run("an unsafe late remote rank cannot release its Host staging", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::RemoteUnsafe);
    });
    run("a failed Phase B Device rank resumes at the proved Host fallback", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::RemoteCopyFailure);
    });
    run("failed Phase A falls back to the Device prefix", [] {
        overlapped_copies_settle_one_verified_boundary(SplitResult::LocalFailure);
    });
    run("allocator can downgrade to Host without a new match", [] { overlap_can_use_the_same_local_admission(true); });
    run("failed directory lookup retains the initial Host hit", [] { overlap_can_use_the_same_local_admission(false); });
    run("a cancelled split keeps Device targets until late rank proof",
        cancelled_split_keeps_device_targets_until_late_rank_proof);
    run("two waiters keep distinct Device targets for one remote read", shared_remote_read_serves_two_independent_device_bindings);
    run("Phase A can complete a Full tail before its predecessor", remote_plan_uses_a_local_row_beyond_the_missing_full_parent);
}
