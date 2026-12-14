#pragma once
#include "repack.h"
#include <cstddef>

// The tiled projection reduces each 256-weight block to one integer
// per column before applying its scales. Group nearby columns at one K.
namespace llmcpu {
struct alignas(32) Slab8 {
    block_q8_K input[8];
    float scales[8];

    void put(int col,const block_q8_K & x) {
        input[col]=x;
        scales[col]=x.d;
    }
};
static_assert(sizeof(Slab8)==2368 && offsetof(Slab8,scales)==2336);
}

extern "C" void llmcpu_q6k_tiled8(int, float *, const void *, const void *);
extern "C" bool llmcpu_tiled_eligible(const ggml_tensor *, const ggml_tensor *);
