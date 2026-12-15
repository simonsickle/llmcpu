#pragma once

#include <algorithm>

// A complete 256-token prompt chunk can be evaluated identically in a
// fresh request. A partial suffix can cross a CPU attention threshold or
// change the last-layer gather. Never reuse an earlier answer as prefill.
namespace llmcpu_prefix {
constexpr int block = 256;

inline int reusable(int common, int previous, int current) {
    if (common < block || previous <= block || current <= block) return 0;
    const int shared = std::min({common, previous - 1, current - 1});
    return shared - shared % block;
}
} // namespace llmcpu_prefix
