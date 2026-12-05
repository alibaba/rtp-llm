#include "rtp_llm/cpp/cache/LinearChunkState.h"

#include <utility>

namespace rtp_llm {

std::unique_ptr<LinearChunkState> LinearChunkState::create(
    Allocate allocate, size_t block_tokens, size_t checkpoint_limit, std::optional<Checkpoint> seed) {
    if (block_tokens == 0 || (seed && (!seed->block || seed->tokens % block_tokens != 0))) {
        return nullptr;
    }
    std::array<Bank, 2> banks;
    for (auto& bank : banks) {
        bank = allocate();
        if (!bank) {
            return nullptr;
        }
    }
    std::vector<Bank> credits;
    if (checkpoint_limit != 0) {
        const size_t publication_pages = reservedPages(checkpoint_limit) - banks.size();
        credits.reserve(publication_pages);
        for (size_t i = 0; i < publication_pages; ++i) {
            auto credit = allocate();
            if (!credit) {
                return nullptr;
            }
            credits.push_back(std::move(credit));
        }
    }
    return std::unique_ptr<LinearChunkState>(new LinearChunkState(
        std::move(banks), block_tokens, checkpoint_limit, std::move(credits), std::move(seed)));
}

LinearChunkState::LinearChunkState(std::array<Bank, 2> banks, size_t block_tokens, size_t checkpoint_limit,
                                   std::vector<Bank> checkpoint_credits, std::optional<Checkpoint> seed):
    banks_(std::move(banks)),
    block_tokens_(block_tokens),
    checkpoint_limit_(checkpoint_limit),
    committed_tokens_(seed ? seed->tokens : 0),
    checkpoint_credits_(std::move(checkpoint_credits)),
    seed_(std::move(seed)) {
    checkpoints_.reserve(checkpoint_limit + 1);
}

size_t LinearChunkState::limitChunkEnd(size_t begin, size_t end, size_t prompt_tokens,
                                      size_t block_tokens, size_t tail_blocks) {
    // Chunk-end selection is a prompt-tail decision: the grant boundary tracks
    // the prompt blocks, not the decode horizon.
    const size_t limit = checkpointLimit(prompt_tokens, prompt_tokens, block_tokens, tail_blocks);
    if (limit == 0) {
        return end;
    }
    const size_t last_page = prompt_tokens / block_tokens;
    const size_t next_page = std::max(begin / block_tokens + 1, last_page - limit + 1);
    const size_t next_end = next_page * block_tokens;
    return isCheckpointEnd(next_end, prompt_tokens, block_tokens, tail_blocks) ? std::min(end, next_end) : end;
}

void LinearChunkState::reseed(std::optional<Checkpoint> seed) {
    committed_tokens_ = seed ? seed->tokens : 0;
    seed_ = std::move(seed);
}

std::optional<LinearChunkState::Write> LinearChunkState::begin(size_t end, bool want_checkpoint) {
    if (pending_ || end <= committed_tokens_) {
        return std::nullopt;
    }
    Bank checkpoint;
    if (want_checkpoint && end / block_tokens_ > committed_tokens_ / block_tokens_ && !checkpoint_credits_.empty()) {
        checkpoint = std::move(checkpoint_credits_.back());
        checkpoint_credits_.pop_back();
    }
    const Bank read = seed_ ? seed_->block : (committed_tokens_ == 0 ? Bank{} : banks_[committed_bank_]);
    pending_.emplace(Write{next_ticket_++, committed_tokens_, end, read, banks_[1 - committed_bank_],
                           std::move(checkpoint)});
    return pending_;
}

bool LinearChunkState::complete(uint64_t ticket, bool success, bool checkpoint_ready) {
    if (!pending_ || pending_->ticket != ticket) {
        return false;
    }
    return completeAccepted(ticket, success ? pending_->end : pending_->begin, success && checkpoint_ready);
}

bool LinearChunkState::completeAccepted(uint64_t ticket, size_t accepted_end, bool checkpoint_ready) {
    if (!pending_ || pending_->ticket != ticket || accepted_end < pending_->begin || accepted_end > pending_->end
        || (checkpoint_ready && (accepted_end == pending_->begin || accepted_end % block_tokens_ != 0))) {
        return false;
    }
    const bool advance = accepted_end > pending_->begin;
    if (advance) {
        if (checkpoint_ready && pending_->checkpoint) {
            checkpoints_.push_back({accepted_end, pending_->checkpoint});
            if (checkpoints_.size() > checkpoint_limit_) {
                if (checkpoints_.front().block.use_count() == 1) {
                    checkpoint_credits_.push_back(std::move(checkpoints_.front().block));
                }
                checkpoints_.erase(checkpoints_.begin());
            }
        }
        committed_tokens_ = accepted_end;
        committed_bank_ = 1 - committed_bank_;
        seed_.reset();
    }
    if ((!advance || !checkpoint_ready) && pending_->checkpoint) {
        checkpoint_credits_.push_back(std::move(pending_->checkpoint));
    }
    pending_.reset();
    return true;
}

std::optional<LinearChunkState::Checkpoint> LinearChunkState::checkpointAtOrBefore(size_t end) const {
    for (auto it = checkpoints_.rbegin(); it != checkpoints_.rend(); ++it) {
        if (it->tokens <= end) {
            return *it;
        }
    }
    return std::nullopt;
}

}  // namespace rtp_llm
