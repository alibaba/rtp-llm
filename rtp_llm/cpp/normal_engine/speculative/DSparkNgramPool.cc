#include "rtp_llm/cpp/normal_engine/speculative/DSparkNgramPool.h"

#if USING_CUDA
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/dspark_ngram.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <algorithm>
#include <map>
#endif

namespace rtp_llm {

DSparkNgramLease::~DSparkNgramLease() {
    if (epoch) {
        // A failed submission quarantines its slot by changing the owner epoch.
        pool->slots[id].owner.compare_exchange_strong(epoch, 0, std::memory_order_release, std::memory_order_relaxed);
    }
}

#if USING_CUDA
namespace {
constexpr int kMaxBatch = SpeculativeExecutionConfig::kNgramMaxDecodeBatch;
using Leases            = std::vector<std::shared_ptr<DSparkNgramLease>>;

// Rejection copies and target preparation borrow PyTorch pool streams. A long seed must
// never run on one of those streams. Keep the external stream valid for allocator events.
c10::cuda::CUDAStream ngramSeedStream(c10::DeviceIndex device) {
    static std::mutex                                        mutex;
    static std::map<c10::DeviceIndex, c10::cuda::CUDAStream> streams;
    std::lock_guard<std::mutex>                              lock(mutex);
    if (const auto it = streams.find(device); it != streams.end())
        return it->second;
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         raw;
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking));
    try {
        auto stream = c10::cuda::getStreamFromExternal(raw, device);
        streams.emplace(device, stream);
        return stream;
    } catch (...) {
        (void)cudaStreamDestroy(raw);
        throw;
    }
}

// Publish one completion event per launch batch. On a launch error prevent reassignment
// of affected slots: a partially enqueued operation can still access their storage.
template<class F>
auto submit(const Leases& leases, torch::Stream stream, F&& launch) {
    auto done = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    try {
        launch();
        done->record(stream);
    } catch (...) {
        for (const auto& lease : leases)
            lease->pool->slots[lease->id].owner.store(UINT64_MAX, std::memory_order_relaxed);
        throw;
    }
    for (const auto& lease : leases)
        lease->pool->slots[lease->id].last_use = done;
    return done;
}
}  // namespace

DSparkNgramPool::DSparkNgramPool(int count, int verify_width, int rate_bank_count, int device):
    slot_count(count),
    width(verify_width),
    slots(std::make_unique<DSparkNgramSlot[]>(count)),
    seed_stream(count ? ngramSeedStream(device) : at::cuda::getDefaultCUDAStream(device)) {
    const c10::cuda::CUDAGuard guard(device);
    const auto                 i32 = torch::TensorOptions().device(seed_stream.device()).dtype(torch::kInt32);
    full_ids                       = torch::empty({kMaxBatch, width}, i32);
    full_rates                     = torch::empty({rate_bank_count, kMaxBatch, width}, i32.dtype(torch::kFloat32));
    candidate_lengths              = torch::empty({kMaxBatch}, i32);
    if (count == 0)
        return;
    storage = makeDSparkNgramPool(count, i32);
    pinned =
        torch::empty({count, kDSparkNgramSeedTokens}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    seed_scratch     = makeDSparkNgramSeedScratch(i32);
    decode_slot_ids  = torch::empty({kMaxBatch}, i32);
    pending_slot_ids = torch::empty({kMaxBatch}, i32);
}

std::shared_ptr<DSparkNgramLease> DSparkNgramPool::acquire() {
    // Zero denotes a free slot and UINT64_MAX a quarantined slot, including after wraparound.
    uint64_t epoch;
    do {
        epoch = next_epoch.fetch_add(1, std::memory_order_relaxed);
    } while (epoch == 0 || epoch == UINT64_MAX);
    const auto self  = shared_from_this();
    auto       lease = std::make_shared<DSparkNgramLease>();
    for (int id = 0; id < slot_count; ++id) {
        auto&    slot    = slots[id];
        uint64_t unowned = 0;
        if (!slot.owner.compare_exchange_strong(unowned, epoch, std::memory_order_acquire, std::memory_order_relaxed))
            continue;
        if (slot.last_use && !slot.last_use->query()) {
            slot.owner.store(0, std::memory_order_release);
            continue;
        }
        lease->id    = id;
        lease->pool  = self;
        lease->epoch = epoch;
        return lease;
    }
    return {};
}

void DSparkNgramPool::seed(const std::shared_ptr<DSparkNgramLease>& lease,
                           const torch::Tensor&                     complete,
                           int                                      end,
                           int                                      limit) {
    const int retained = std::min(end, kDSparkNgramSeedTokens);
    auto      dst      = pinned.select(0, lease->id).narrow(0, 0, retained);
    auto      src      = complete.select(0, 0).narrow(0, end - retained, retained);
    dst.copy_(src);
    // Multiple RPC threads may seed concurrently. Only their command submission shares scratch.
    // Lookup and delayed accepted-packet appends never take the seed-submission lock.
    std::lock_guard<std::mutex>  lock(seed_mutex);
    cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(seed_stream));
    lease->ready =
        submit({lease}, seed_stream, [&] { seedDSparkNgramSlot(storage, lease->id, dst, end, seed_scratch, limit); });
    lease->seeded_end = end;
}

void DSparkNgramPool::appendHandoff(const std::shared_ptr<DSparkNgramLease>& lease,
                                    const torch::Tensor&                     complete,
                                    int                                      end) {
    if (lease->seeded_end == end)
        return;
    TORCH_CHECK(end > lease->seeded_end, "DSpARK handoff rewound the admitted prompt");
    cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(seed_stream));
    const auto                   row    = complete.select(0, 0);
    const auto*                  tokens = row.data_ptr<int32_t>();
    lease->ready                        = submit({lease}, seed_stream, [&] {
        for (int i = lease->seeded_end; i < end; ++i)
            appendDSparkNgramAnchor(storage, lease->id, tokens[i * row.stride(0)]);
    });
    lease->seeded_end                   = end;
}

void DSparkNgramPool::extend(DSparkNgramRound&    round,
                             const Leases&        leases,
                             const torch::Tensor& neural,
                             const torch::Tensor& rates,
                             int                  rate_bank,
                             torch::Tensor&       ids,
                             torch::Tensor&       extended_rates,
                             torch::Tensor&       lengths,
                             bool                 all_fake) {
    const int64_t batch = neural.size(0);
    TORCH_CHECK(batch <= kMaxBatch, "DSpARK ngram batch exceeds its startup capacity");
    const auto main = cuda_graph::graphGetCurrentStream();
    ids             = full_ids.narrow(0, 0, batch);
    extended_rates  = full_rates.select(0, rate_bank).narrow(0, 0, batch);
    lengths         = candidate_lengths.narrow(0, 0, batch);
    for (const auto* view : {&ids, &extended_rates, &lengths}) {
        c10::cuda::CUDACachingAllocator::recordStream(view->storage().data_ptr(), main);
    }
    if (all_fake) {
        ids.zero_();
        extended_rates.zero_();
        lengths = torch::Tensor();
        return;
    }

    std::vector<int32_t> ids_for_lookup(batch, -1);
    for (int64_t row = 0; row < static_cast<int64_t>(leases.size()); ++row) {
        const auto& lease = leases[row];
        if (!lease)
            continue;
        if (!lease->attached && lease->ready->query()) {
            lease->attached = true;
            lease->ready.reset();
        }
        if (lease->attached) {
            ids_for_lookup[row] = lease->id;
            round.ready.push_back(lease);
        } else {
            round.max_pending_rounds = std::max(round.max_pending_rounds, ++lease->pending_rounds);
            if (round.pending_ids.empty())
                round.pending_ids.resize(batch, -1);
            round.pending_ids[row] = lease->id;
            round.pending.push_back(lease);
        }
    }
    if (round.ready.empty()) {
        // Pending seeds and K=0 still verify neural candidates at the configured W stride.
        ids.narrow(1, 0, neural.size(1)).copy_(neural);
        ids.narrow(1, neural.size(1), width - neural.size(1)).zero_();
        extended_rates.narrow(1, 0, rates.size(1)).copy_(rates);
        extended_rates.narrow(1, rates.size(1), width - rates.size(1)).zero_();
        lengths.fill_(neural.size(1));
        return;
    }
    round.slot_ids = decode_slot_ids.narrow(0, 0, batch);
    submit(round.ready, main, [&] {
        uploadDSparkNgramSlotIds(ids_for_lookup, round.slot_ids);
        extendDSparkNgramTail(storage, round.slot_ids, neural, ids, lengths, extended_rates, rates);
    });
}

void DSparkNgramPool::append(const DSparkNgramRound& round,
                             const torch::Tensor&    accepted,
                             const torch::Tensor&    lengths) {
    const auto                    main = cuda_graph::graphGetCurrentStream();
    std::shared_ptr<torch::Event> produced;
    if (!round.ready.empty()) {
        produced =
            submit(round.ready, main, [&] { appendDSparkNgramHistory(storage, round.slot_ids, accepted, lengths); });
    }
    if (round.pending.empty())
        return;
    if (!produced) {
        produced = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        produced->record(main);
    }
    cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(seed_stream));
    // Only the side stream waits. While its index catches up, the decode stream keeps using neural candidates.
    produced->block(seed_stream);
    auto pending = pending_slot_ids.narrow(0, 0, accepted.size(0));
    auto done    = submit(round.pending, seed_stream, [&] {
        uploadDSparkNgramSlotIds(round.pending_ids, pending);
        appendDSparkNgramHistory(storage, pending, accepted, lengths);
    });
    for (const auto& lease : round.pending)
        lease->ready = done;
}
#endif
}  // namespace rtp_llm
