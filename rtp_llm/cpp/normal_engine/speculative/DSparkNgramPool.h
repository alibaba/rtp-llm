#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>
#include <c10/core/Event.h>
#include <torch/torch.h>

namespace rtp_llm {

struct DSparkNgramSlot {
    std::atomic<uint64_t>         owner{0};
    std::shared_ptr<torch::Event> last_use;
};

struct DSparkNgramPool;

// One owner per request, including while its first seed or a delayed append is in flight.
struct DSparkNgramLease {
    std::shared_ptr<DSparkNgramPool> pool;
    int                              id             = -1;
    uint64_t                         epoch          = 0;
    int                              seeded_end     = 0;
    bool                             attached       = false;
    int64_t                          pending_rounds = 0;
    std::shared_ptr<torch::Event>    ready;
    ~DSparkNgramLease();
};

struct DSparkNgramRound {
    int64_t                                        max_pending_rounds = 0;
    std::vector<std::shared_ptr<DSparkNgramLease>> ready;
    std::vector<std::shared_ptr<DSparkNgramLease>> pending;
    std::vector<int32_t>                           pending_ids;
    torch::Tensor                                  slot_ids;
};

struct DSparkNgramPool: public std::enable_shared_from_this<DSparkNgramPool> {
    DSparkNgramPool(int slots, int width, int rate_bank_count, int device);
    std::shared_ptr<DSparkNgramLease> acquire();
    void seed(const std::shared_ptr<DSparkNgramLease>& lease, const torch::Tensor& complete, int end, int limit);
    void appendHandoff(const std::shared_ptr<DSparkNgramLease>& lease, const torch::Tensor& complete, int end);
    void extend(DSparkNgramRound&                                     round,
                const std::vector<std::shared_ptr<DSparkNgramLease>>& leases,
                const torch::Tensor&                                  neural,
                const torch::Tensor&                                  rates,
                int                                                   rate_bank,
                torch::Tensor&                                        ids,
                torch::Tensor&                                        extended_rates,
                torch::Tensor&                                        lengths,
                bool                                                  all_fake = false);
    void append(const DSparkNgramRound& round, const torch::Tensor& accepted, const torch::Tensor& lengths);

    const int                          slot_count;
    const int                          width;
    std::unique_ptr<DSparkNgramSlot[]> slots;
    std::atomic<uint64_t>              next_epoch{1};
    torch::Tensor                      storage, pinned, seed_scratch, decode_slot_ids, pending_slot_ids;
    torch::Tensor                      full_ids, full_rates, candidate_lengths;
    torch::Stream                      seed_stream;
    std::mutex                         seed_mutex;
};

}  // namespace rtp_llm
