#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rtp_llm {

// Model inputs place every decode row first, then one row per context stream,
// so each request owns a contiguous model-batch row range.
struct QsaRequestRows {
    size_t begin = 0;
    size_t count = 0;
};

// Per-row HiSparse verdicts for one step. Row errors are TP-consistent before
// they arrive here (the model all-reduces them with Max), so every rank
// settles the same requests without an extra abort collective.
class QsaRowSettlement {
public:
    explicit QsaRowSettlement(size_t rows): row_failed_(rows, 0) {}

    size_t rows() const {
        return row_failed_.size();
    }

    // Accumulate one forward phase. A row that failed any phase can never
    // publish, so the verdict is sticky across proposal, verify and commit.
    void absorb(const int32_t* errors, size_t count) {
        // Fail closed: a verdict vector shorter than the batch would leave
        // rows unjudged, which is worse than rejecting the whole batch.
        if (count < row_failed_.size()) {
            std::fill(row_failed_.begin(), row_failed_.end(), uint8_t{1});
            return;
        }
        for (size_t row = 0; row < row_failed_.size(); ++row) {
            if (errors[row] != 0) {
                row_failed_[row] = 1;
            }
        }
    }

    // Wire format for a TP agreement: 0 = publishable, 1 = failed.
    std::vector<int32_t> verdicts() const {
        return std::vector<int32_t>(row_failed_.begin(), row_failed_.end());
    }

    // The request's own transaction failed (staged Main seal, publication).
    void failRequest(const QsaRequestRows& request) {
        const size_t end = request.begin + request.count;
        for (size_t row = request.begin; row < end && row < row_failed_.size(); ++row) {
            row_failed_[row] = 1;
        }
    }

    bool rowCommitted(size_t row) const {
        return row < row_failed_.size() && row_failed_[row] == 0;
    }

    bool anyRowCommitted() const {
        return std::any_of(row_failed_.begin(), row_failed_.end(), [](uint8_t failed) { return failed == 0; });
    }

    // A request publishes only when all of its rows passed all phases.
    bool requestClean(const QsaRequestRows& request) const {
        const size_t end = request.begin + request.count;
        if (request.count == 0 || end > row_failed_.size()) {
            return false;
        }
        for (size_t row = request.begin; row < end; ++row) {
            if (row_failed_[row] != 0) {
                return false;
            }
        }
        return true;
    }

private:
    std::vector<uint8_t> row_failed_;
};

}  // namespace rtp_llm
