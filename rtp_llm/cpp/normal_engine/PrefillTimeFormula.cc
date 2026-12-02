#include "rtp_llm/cpp/normal_engine/PrefillTimeFormula.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace rtp_llm {

PrefillTimeFormula::PrefillTimeFormula(Expression expression): expression_(std::move(expression)) {}

class PrefillTimeFormula::Parser {
public:
    explicit Parser(const std::string& source): source_(source) {}

    Expression parse() {
        auto result = expression(0, 0, false);
        if (peek() != '\0' || pos_ != source_.size())
            throw std::invalid_argument("unexpected trailing input");
        return result;
    }

private:
    char peek() {
        while (pos_ < source_.size() && std::isspace(static_cast<unsigned char>(source_[pos_])))
            ++pos_;
        return source_[pos_];
    }

    void expect(char token) {
        if (peek() != token)
            throw std::invalid_argument("unexpected token");
        ++pos_;
    }

    std::string identifier() {
        peek();
        const auto start = pos_;
        while (std::isalnum(static_cast<unsigned char>(source_[pos_])) || source_[pos_] == '_')
            ++pos_;
        if (start == pos_)
            throw std::invalid_argument("expected identifier");
        return source_.substr(start, pos_ - start);
    }

    // Math.pow returns NaN for a unit base and a non-finite exponent.
    static double power(double base, double exponent) {
        if (std::abs(base) == 1.0 && !std::isfinite(exponent))
            return std::numeric_limits<double>::quiet_NaN();
        return std::pow(base, exponent);
    }

    Expression expression(int min_precedence, unsigned depth, bool in_sum) {
        if (depth > 256)
            throw std::invalid_argument("expression nested too deeply");
        auto lhs = primary(depth, in_sum);
        for (;;) {
            const char op = peek();
            int        precedence;
            switch (op) {
                case '+':
                case '-':
                    precedence = 1;
                    break;
                case '*':
                case '/':
                    precedence = 2;
                    break;
                case '^':
                    precedence = 3;
                    break;
                default:
                    return lhs;
            }
            if (precedence < min_precedence)
                return lhs;
            ++pos_;
            auto rhs = expression(precedence + (op != '^'), depth + 1, in_sum);
            lhs      = [op, left = std::move(lhs), right = std::move(rhs)](const Batch& batch, const Item* item) {
                const double x = left(batch, item), y = right(batch, item);
                switch (op) {
                    case '+':
                        return x + y;
                    case '-':
                        return x - y;
                    case '*':
                        return x * y;
                    case '/':
                        return x / y;
                    default:
                        return power(x, y);
                }
            };
        }
    }

    Expression primary(unsigned depth, bool in_sum) {
        const char token = peek();
        if (token == '+' || token == '-') {
            ++pos_;
            auto value = expression(4, depth + 1, in_sum);
            if (token == '+')
                return value;
            return [value = std::move(value)](const Batch& b, const Item* i) { return -value(b, i); };
        }
        if (token == '(') {
            ++pos_;
            auto value = expression(0, depth + 1, in_sum);
            expect(')');
            return value;
        }
        if (std::isdigit(static_cast<unsigned char>(token)) || token == '.') {
            const char*  start  = source_.c_str() + pos_;
            char*        end    = nullptr;
            const double number = std::strtod(start, &end);
            if (start == end || (token == '0' && (start[1] == 'x' || start[1] == 'X'))) {
                throw std::invalid_argument("invalid decimal number");
            }
            pos_ += end - start;
            return [number](const Batch&, const Item*) { return number; };
        }

        const auto name = identifier();
        if (peek() != '(')
            return variable(name, in_sum);
        ++pos_;
        if (name == "param") {
            const char first = peek();
            if (!std::isalpha(static_cast<unsigned char>(first)) && first != '_') {
                throw std::invalid_argument("invalid parameter name");
            }
            const auto parameter = identifier();
            expect(',');
            auto init = expression(0, depth + 1, in_sum);
            expect(')');
            const std::vector<Item> empty;
            const double            value = init(Batch{empty}, nullptr);
            auto [it, inserted]           = parameters_.emplace(parameter, value);
            if (!inserted && it->second != value)
                throw std::invalid_argument("inconsistent parameter");
            return [value](const Batch&, const Item*) { return value; };
        }
        auto left = expression(0, depth + 1, in_sum || name == "sum");
        if (name == "sum") {
            expect(')');
            return [arg = std::move(left)](const Batch& b, const Item* i) {
                if (i || b.items.empty())
                    return arg(b, i);
                double sum = 0;
                for (const auto& member : b.items)
                    sum += arg(b, &member);
                return sum;
            };
        }
        static const std::unordered_map<std::string, double (*)(double)> unary = {
            {"abs", std::fabs},
            {"sqrt", std::sqrt},
            {"log", std::log},
            {"exp", std::exp},
        };
        if (auto it = unary.find(name); it != unary.end()) {
            expect(')');
            return [fn = it->second, arg = std::move(left)](const Batch& b, const Item* i) { return fn(arg(b, i)); };
        }
        static const std::unordered_map<std::string, double (*)(double, double)> binary = {
            {"pow", power},
            {"min",
             [](double a, double b) {
                 if (std::isnan(a) || std::isnan(b))
                     return std::numeric_limits<double>::quiet_NaN();
                 return a == b && std::signbit(b) ? b : std::min(a, b);
             }},
            {"max",
             [](double a, double b) {
                 if (std::isnan(a) || std::isnan(b))
                     return std::numeric_limits<double>::quiet_NaN();
                 return a == b && std::signbit(a) ? b : std::max(a, b);
             }},
        };
        auto op = binary.find(name);
        if (op == binary.end())
            throw std::invalid_argument("unknown function");
        expect(',');
        auto right = expression(0, depth + 1, in_sum);
        expect(')');
        return [fn = op->second, lhs = std::move(left), rhs = std::move(right)](const Batch& b, const Item* i) {
            return fn(lhs(b, i), rhs(b, i));
        };
    }

    static Expression variable(const std::string& name, bool in_sum) {
        static const std::unordered_map<std::string, Expression> variables = {
            {"batchSize", [](const Batch& b, auto*) { return b.items.size(); }},
            {"totalInputTokens", [](const Batch& b, auto*) { return b.total_input; }},
            {"totalHitCacheTokens", [](const Batch& b, auto*) { return b.total_hit; }},
            {"totalComputeTokens", [](const Batch& b, auto*) { return b.total_input - b.total_hit; }},
            {"maxInputTokens", [](const Batch& b, auto*) { return b.max_input; }},
            {"maxComputeTokens", [](const Batch& b, auto*) { return b.max_compute; }},
            {"inputTokens", [](const Batch&, const Item* i) { return i ? i->input_tokens : 0; }},
            {"hitCacheTokens", [](const Batch&, const Item* i) { return i ? i->hit_tokens : 0; }},
            {"computeTokens", [](const Batch&, const Item* i) { return i ? i->input_tokens - i->hit_tokens : 0; }},
            {"hasHitCache", [](const Batch&, const Item* i) { return i && i->hit_tokens > 0; }},
        };
        auto it = variables.find(name);
        if (it == variables.end())
            throw std::invalid_argument("unknown variable");
        if (in_sum && name != "inputTokens" && name != "hitCacheTokens" && name != "computeTokens"
            && name != "hasHitCache") {
            throw std::invalid_argument("batch variable inside sum");
        }
        return it->second;
    }

    const std::string&                      source_;
    size_t                                  pos_ = 0;
    std::unordered_map<std::string, double> parameters_;
};

std::optional<PrefillTimeFormula> PrefillTimeFormula::parse(const std::string& expression) {
    try {
        return PrefillTimeFormula(Parser(expression).parse());
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

double PrefillTimeFormula::predictMs(const std::vector<Item>& items) const {
    if (items.empty())
        return 0;
    Batch batch{items};
    for (const auto& item : items) {
        if (item.hit_tokens < 0 || item.hit_tokens > item.input_tokens)
            return std::numeric_limits<double>::quiet_NaN();
        batch.total_input += item.input_tokens;
        batch.total_hit += item.hit_tokens;
        batch.max_input   = std::max(batch.max_input, double(item.input_tokens));
        batch.max_compute = std::max(batch.max_compute, double(item.input_tokens - item.hit_tokens));
    }
    return expression_(batch, nullptr);
}

}  // namespace rtp_llm
