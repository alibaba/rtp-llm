#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace rtp_llm {

class PrefillTimeFormula {
public:
    struct Item {
        int input_tokens;
        int hit_tokens;
    };

    // Returns an empty optional for an empty or invalid expression.
    static std::optional<PrefillTimeFormula> parse(const std::string& expression);
    double                                   predictMs(const std::vector<Item>& items) const;

private:
    struct Batch {
        const std::vector<Item>& items;
        double                   total_input = 0, total_hit = 0, max_input = 0, max_compute = 0;
    };
    using Expression = std::function<double(const Batch&, const Item*)>;
    explicit PrefillTimeFormula(Expression expression);
    class Parser;
    Expression expression_;
};

}  // namespace rtp_llm
