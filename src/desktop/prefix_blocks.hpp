#pragma once

#include <algorithm>
#include <cstdint>

// A complete 256-token prompt chunk can be evaluated identically in a
// fresh request. A partial suffix can cross a CPU attention threshold or
// change the last-layer gather. Never reuse an earlier answer as prefill.
namespace llmcpu_prefix {
constexpr int block = 256;

// Require a full, unscaled context. Granite was trained with 4096 positions.
inline bool supported(int ctx, uint32_t actual, int trained, bool qwen, bool granite) {
    if (ctx != 2048 && ctx != 4096 && ctx != 8192) return false;
    return uint32_t(ctx) == actual && ctx <= trained && (qwen || (granite && ctx <= 4096));
}

inline int reusable(int common, int previous, int current) {
    if (common < block || previous <= block || current <= block) return 0;
    const int shared = std::min({common, previous - 1, current - 1});
    return shared - shared % block;
}
// Keep all complete chunks at their original positions. A shorter
// terminal chunk must preserve the 64-query CPU attention path and
// may only remove whole 16-column mapped Q8_0 prompt tiles.
constexpr int partial_step = 16;
constexpr int tiled_queries = 64;

inline int partial(int common, int previous, int current) {
    const int base = reusable(common, previous, current);
    if (common <= base || common > current || previous <= base || current <= base ||
        previous > 2048 || current > 2048) return base;
    const int old_tail = previous - base;
    const int new_tail = current - base;
    if (old_tail > block || new_tail > block ||
        (old_tail >= tiled_queries) != (new_tail >= tiled_queries)) return base;
    const int reserve = new_tail >= tiled_queries ? tiled_queries : partial_step;
    const int room = std::min({common - base, old_tail - reserve, new_tail - reserve});
    return room < partial_step ? base : base + room - room % partial_step;
}

// Mapped dense Q4_K_M models retain a whole 64-query tile in each
// terminal chunk. Discard only aligned groups of four 8-column products.
// Never shift a subsequent microbatch or use a previous answer as input.
constexpr int dense_step = 32;

inline int dense_partial(int common, int previous, int current) {
    const int base = reusable(common, previous, current);
    if (common <= base || common > current || previous <= base || current <= base ||
        previous > 2048 || current > 2048) return base;
    const int old_tail = previous - base;
    const int new_tail = current - base;
    if (old_tail > block || new_tail > block) return base;
    const int room = std::min({common - base, old_tail - tiled_queries, new_tail - tiled_queries});
    return room < dense_step ? base : base + room - room % dense_step;
}
} // namespace llmcpu_prefix
