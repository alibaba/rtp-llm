#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace rtp_llm {

// One sequence's two private GDN banks. The writer receives separate read and
// write positions and settles the ticket only after all writes/copies complete.
class LinearChunkState {
public:
    using Bank = std::shared_ptr<const int32_t>;
    using Allocate = std::function<Bank()>;

    struct Checkpoint {
        size_t tokens;
        Bank   block;
    };

    struct Write {
        uint64_t    ticket;
        size_t      begin;
        size_t      end;
        Bank        read;
        Bank        write;
        Bank        checkpoint;
    };

    static std::unique_ptr<LinearChunkState> create(Allocate allocate,
                                                    size_t block_tokens,
                                                    size_t checkpoint_limit,
                                                    std::optional<Checkpoint> seed = std::nullopt);

    // Publication credit must cover every aligned checkpoint the request can
    // still reach. A short prompt with a long decode crosses block boundaries
    // after admission, so size the credit from the reachable length, not the
    // prompt alone; `tail_blocks` still caps it.
    static size_t checkpointLimit(size_t prompt_tokens, size_t reachable_tokens, size_t block_tokens,
                                  size_t tail_blocks) {
        return std::min(std::max(prompt_tokens, reachable_tokens) / block_tokens, tail_blocks);
    }

    static size_t reservedPages(size_t limit) { return limit == 0 ? 2 : 3 + limit; }

    static bool isCheckpointEnd(size_t end, size_t prompt_tokens, size_t stride, size_t tail_blocks) {
        return end > 0 && end <= prompt_tokens && end % stride == 0 && prompt_tokens / stride - end / stride < tail_blocks;
    }

    // End the grant at the next selected aligned tail checkpoint when it
    // would otherwise cross it. The final, possibly partial chunk is unchanged.
    static size_t limitChunkEnd(size_t begin, size_t end, size_t prompt_tokens,
                                size_t block_tokens, size_t tail_blocks);

    bool awaitingFirstChunk() const { return next_ticket_ == 1; }
    void reseed(std::optional<Checkpoint> seed);

    // The writer copies the completed work bank into checkpoint when present.
    std::optional<Write> begin(size_t end, bool want_checkpoint);
    bool complete(uint64_t ticket, bool success, bool checkpoint_ready);

    // For verify, the writer replays the accepted prefix into the pending
    // write bank before the fence. Returning to begin discards the bank.
    bool completeAccepted(uint64_t ticket, size_t accepted_end, bool checkpoint_ready);

    size_t committedTokens() const { return committed_tokens_; }
    std::optional<Checkpoint> checkpointAtOrBefore(size_t end) const;

private:
    LinearChunkState(std::array<Bank, 2> banks, size_t block_tokens, size_t checkpoint_limit,
                     std::vector<Bank> checkpoint_credits, std::optional<Checkpoint> seed);

    std::array<Bank, 2>   banks_;
    size_t                block_tokens_;
    size_t                checkpoint_limit_;
    size_t                committed_tokens_;
    size_t                committed_bank_ = 0;
    uint64_t              next_ticket_ = 1;
    std::vector<Bank> checkpoint_credits_;
    std::optional<Checkpoint> seed_;
    std::optional<Write>      pending_;
    // The provider may publish a copy of a checkpoint lease. Aging an entry
    // here releases this request's ownership, leaving any tree owner intact.
    std::vector<Checkpoint> checkpoints_;
};

}  // namespace rtp_llm
