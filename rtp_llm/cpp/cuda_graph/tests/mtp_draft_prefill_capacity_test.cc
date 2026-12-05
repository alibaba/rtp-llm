#include "rtp_llm/cpp/utils/math_utils.h"

#include <stdexcept>

int main() {
    for (size_t requests = 1; requests <= 64; ++requests) {
        for (size_t query_width = 1; query_width <= 16; ++query_width) {
            for (size_t sp = 1; sp <= 16; ++sp) {
                size_t expected = requests;
                while (expected * query_width % sp != 0) {
                    ++expected;
                }
                if (rtp_llm::padSequenceParallelRequests(requests, query_width, sp) != expected) {
                    throw std::runtime_error("request padding must be the smallest SP-compatible count");
                }
            }
        }
    }
}
