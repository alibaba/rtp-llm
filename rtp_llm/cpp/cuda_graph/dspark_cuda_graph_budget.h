#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace rtp_llm {

// The budget counts draft positions; every request also contributes its anchor.
// Full width uses the dense backend and must never reuse packed metadata.
struct DSparkCudaGraphBudget {
    double budget;
    bool   packed;

    int tokensPerBatch() const {
        return static_cast<int>(std::ceil(budget)) + 1;
    }
};

inline std::vector<DSparkCudaGraphBudget>
makeDSparkCudaGraphBudgets(int gamma, double configured_budget, bool adaptive) {
    if (gamma <= 0 || gamma == std::numeric_limits<int>::max() || !std::isfinite(configured_budget)
        || (configured_budget < 0 && configured_budget != -1) || configured_budget > gamma
        || (adaptive && configured_budget != std::floor(configured_budget))) {
        throw std::invalid_argument("invalid DSpARK CUDA graph budget");
    }
    std::vector<DSparkCudaGraphBudget> budgets;
    if (adaptive) {
        budgets.reserve(static_cast<size_t>(gamma) + 1);
        // Every rank captures in this order, independent of its online policy.
        for (int budget = 0; budget <= gamma; ++budget) {
            budgets.push_back({static_cast<double>(budget), budget < gamma});
        }
    } else {
        const double budget = configured_budget < 0 ? gamma : configured_budget;
        budgets.push_back({budget, budget < gamma});
    }
    return budgets;
}

inline std::optional<size_t> selectDSparkCudaGraphBudget(const std::vector<DSparkCudaGraphBudget>& budgets,
                                                         bool                                      packed,
                                                         int64_t                                   batch,
                                                         int64_t                                   tokens) {
    if (batch <= 0 || tokens <= 0 || tokens % batch != 0) {
        return std::nullopt;
    }
    const int64_t width = tokens / batch;
    for (size_t index = 0; index < budgets.size(); ++index) {
        if (budgets[index].packed == packed && budgets[index].budget == width - 1) {
            return index;
        }
    }
    return std::nullopt;
}

// Actual immutable capture geometry, queried before any proposal RNG draw.
struct DSparkCapturedCapacity {
    int64_t graph_batch;
    int64_t token_capacity;
    int     capture_budget;  // Fractional bank: maximum draft capacity of a single dummy row.

    // Nonzero for an exact fractional budget at this live batch size. Integer
    // fixed banks retain their policy of spending spare captured capacity.
    int64_t exact_query_rows = 0;

    bool operator==(const DSparkCapturedCapacity& other) const {
        return graph_batch == other.graph_batch && token_capacity == other.token_capacity
               && capture_budget == other.capture_budget && exact_query_rows == other.exact_query_rows;
    }
};

// Each configured capture bucket remains one graph. Slot B maps directly to
// the next captured G and stores both live query rows Q(B) and capacity C(G).
inline std::vector<DSparkCapturedCapacity> makeDSparkFractionalCapacityTable(const std::vector<int>& capture_batches,
                                                                             const std::vector<int64_t>& draft_rows) {
    if (capture_batches.empty() || draft_rows.size() < 2 || draft_rows[1] <= 0
        || draft_rows[1] >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument("invalid fractional DSpARK capture budget");
    }
    const int  max_dummy_draft = static_cast<int>(draft_rows[1]);
    const auto query_rows      = [&draft_rows](int64_t batch) {
        const auto drafts = draft_rows.at(batch);
        if (drafts > std::numeric_limits<int32_t>::max() - batch) {
            throw std::overflow_error("DSpARK capture rows exceed int32");
        }
        return batch + drafts;
    };
    std::vector<DSparkCapturedCapacity> table(1);
    for (const int graph_batch : capture_batches) {
        if (graph_batch <= 0 || static_cast<size_t>(graph_batch) < table.size()) {
            throw std::invalid_argument("DSpARK capture batches must be positive and strictly increasing");
        }
        const int64_t capacity = query_rows(graph_batch);
        for (int64_t b = static_cast<int64_t>(table.size()); b < graph_batch; ++b) {
            table.push_back({graph_batch, capacity, max_dummy_draft, query_rows(b)});
        }
        table.push_back({graph_batch, capacity, max_dummy_draft, capacity});
    }
    return table;
}

struct DSparkCapacityPlan {
    DSparkCapturedCapacity graph;
    int64_t                real_batch;
    int64_t                query_rows;

    int64_t draftBudget() const {
        return query_rows - real_batch;
    }
};

inline std::optional<DSparkCapacityPlan>
makeDSparkCapacityPlan(const DSparkCapturedCapacity& graph, int64_t real_batch, int gamma) {
    if (gamma <= 0 || gamma == std::numeric_limits<int>::max() || graph.capture_budget < 0
        || graph.capture_budget > gamma || real_batch <= 0 || graph.graph_batch < real_batch
        || graph.token_capacity > std::numeric_limits<int32_t>::max() || graph.exact_query_rows < 0) {
        return std::nullopt;
    }
    const int64_t width = static_cast<int64_t>(graph.capture_budget) + 1;
    if (graph.graph_batch > std::numeric_limits<int64_t>::max() / width
        || real_batch > std::numeric_limits<int64_t>::max() / (gamma + 1)) {
        return std::nullopt;
    }
    if (graph.exact_query_rows > 0) {
        const int64_t rows = graph.exact_query_rows;
        if (rows < real_batch || rows > real_batch * width || rows > graph.token_capacity
            || graph.token_capacity - rows > (graph.graph_batch - real_batch) * width) {
            return std::nullopt;
        }
        return DSparkCapacityPlan{graph, real_batch, rows};
    }
    if (graph.capture_budget >= gamma || graph.token_capacity != graph.graph_batch * width) {
        return std::nullopt;
    }
    return DSparkCapacityPlan{graph, real_batch, std::min(graph.token_capacity, real_batch * (gamma + 1))};
}

// A unique fixed bank serves its frozen capacity plan, or the unchanged
// B*(k+1) geometry used by whole-idle-DP fake alignment. No Q/B bank inference.
inline bool isDSparkCapacityShape(const DSparkCapacityPlan& plan, int64_t rows) {
    return rows == plan.query_rows
           || (plan.graph.exact_query_rows == 0 && rows == plan.real_batch * (plan.graph.capture_budget + 1));
}

inline int64_t dsparkDummyQueryLength(int64_t real_rows, int64_t capacity, int64_t ghost, int width) {
    return std::clamp<int64_t>(capacity - real_rows - ghost * width, 0, width);
}

}  // namespace rtp_llm
