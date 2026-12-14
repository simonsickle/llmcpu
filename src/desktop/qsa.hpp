#pragma once
#include "ggml.h"
#include <algorithm>
#include <cstdint>

// The only consumers of these internal scores and IDs are Qwen4's
// grouped and ungrouped row-list builders. Never tag a general top-k.
namespace llmcpu::qsa {
constexpr int32_t mask_only = 0x514d534b; // QMSK
constexpr int32_t full_set  = 0x5146554c; // QFUL

// A group cannot pick more distinct pools than exist. Bound the union
// first, then add space for each query's independent tail and pad once.
// The graph supplies positive int32 dimensions, group <= 32 and
// top*block + tail <= uint32_max.
inline int64_t extent(int64_t pools, int64_t top, int64_t block, int64_t group, int64_t tail) {
    const int64_t live = std::min(pools,group*top)*block + group*tail;
    return (live+255)/256*256;
}

int mode();
int64_t compact(int64_t original, int64_t pools, int64_t top, int64_t block,
                int64_t group, int64_t tail);
void tag(ggml_tensor * indices, ggml_tensor * scores, int level);
void natural(int32_t * dst, int count);
bool support(ggml_tensor * dst, int first, int end);
} // namespace llmcpu::qsa
