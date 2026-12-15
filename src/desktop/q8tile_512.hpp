#pragma once
#ifndef LLMCPU_TEST_AVX2_ONLY
#include "cpu.hpp"
#include "rows.h"
#include <algorithm>

extern "C" {
uint32_t llmcpu_q8t_x16(int, void *, const llmcpu_row *);
void llmcpu_q8t_w3(int, void *, const void *, size_t);
void llmcpu_q8t_3x16(int, float *, const void *, const void *, int, size_t);
void llmcpu_fold_scatter16(int, const llmcpu_row *, const float *, size_t, int);
}

// Use at most the existing 144 KiB activation panel, even for 64
// tokens. Each group of sixteen uses 576 bytes per Q8_0 input block
// and 64 bytes per output row. Three rows of weights share the balance.
template<size_t Capacity>
static int llmcpu_q8t_cap(int blocks, int rows) {
    if (blocks<1 || blocks>128 || rows<16 || rows>128 || Capacity<size_t(blocks)*208) return 0;
    return std::min(4,int((Capacity-blocks*208)/(576*blocks+64*rows)));
}

template<size_t Capacity>
static bool llmcpu_q8t(int blocks, const char * w, size_t stride, int rows, const llmcpu_row * v,
                       int groups, unsigned char (&panel)[Capacity]) {
    if (groups<1 || groups>llmcpu_q8t_cap<Capacity>(blocks,rows) ||
        stride<size_t(blocks)*34 || size_t(rows)>SIZE_MAX/stride || !llmcpu_avx512()) return false;

    float * values = reinterpret_cast<float *>(panel+groups*blocks*576);
    unsigned char * pw = panel+groups*(blocks*576+rows*64);
    // GGML's signed-byte negation wraps at -128. Preflight all groups
    // before writing any result, so a decline is safe to retry.
    for (int g=0; g<groups; ++g)
        if (llmcpu_q8t_x16(blocks,panel+g*blocks*576,v+16*g)) return false;
    for (int row=0; row<rows; row+=3) {
        // At most two duplicated rows, no speculative out-of-bounds reads.
        const int i = std::min(row,rows-3);
        llmcpu_q8t_w3(blocks,pw,w+stride*i,stride);
        llmcpu_q8t_3x16(blocks,values+i*16,pw,panel,groups,rows*64);
    }
    const int whole = rows & ~15;
    for (int g=0; g<groups; ++g) {
        const float * y = values+rows*16*g;
        llmcpu_fold_scatter16(whole,v+16*g,y,0,16);
        for (int i=whole; i<rows; ++i)
            for (int j=0; j<16; ++j) v[g*16+j].output[i] = y[i*16+j];
    }
    return true;
}
#endif
