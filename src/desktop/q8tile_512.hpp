#pragma once
#ifndef LLMCPU_TEST_AVX2_ONLY
#include "cpu.hpp"
#include "rows.h"
#include <algorithm>

extern "C" {
uint32_t llmcpu_q8t_x16(int, void *, const llmcpu_row *);
void llmcpu_q8t_w3(int, void *, const void *, size_t);
void llmcpu_q40t_w3(int, void *, const void *, size_t);
void llmcpu_q50t_w3(int, void *, const void *, size_t);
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

template<int Bits=8, size_t Capacity>
static bool llmcpu_q8t(int blocks, const char * w, size_t stride, int rows, const llmcpu_row * v,
                       int groups, unsigned char (&panel)[Capacity], int count=64) {
    static_assert(Bits==4 || Bits==5 || Bits==8);
    constexpr auto pack=Bits==4 ? llmcpu_q40t_w3 : Bits==5 ? llmcpu_q50t_w3 : llmcpu_q8t_w3;
    if (groups<1 || groups>llmcpu_q8t_cap<Capacity>(blocks,rows) ||
        count<16*groups-4 || stride<size_t(blocks)*(4*Bits+2) || size_t(rows)>SIZE_MAX/stride || !llmcpu_avx512()) return false;

    float * values = reinterpret_cast<float *>(panel+groups*blocks*576);
    unsigned char * pw = panel+groups*(blocks*576+rows*64);
    // GGML's signed-byte negation wraps at -128. Preflight all groups
    // before writing any result, so a decline is safe to retry.
    for (int g=0; g<groups; ++g) {
        const auto * inputs=v+16*g;
        llmcpu_row tail[16];
        const int n=count-16*g;
        if (n<16) {
            // At most four lanes repeat a valid input. Their results
            // are discarded before scattering into model storage.
            for (int i=0; i<16; ++i) tail[i]=inputs[std::min(i,n-1)];
            inputs=tail;
        }
        if (llmcpu_q8t_x16(blocks,panel+g*blocks*576,inputs)) return false;
    }
    for (int row=0; row<rows; row+=3) {
        // At most two duplicated rows, no speculative out-of-bounds reads.
        const int i = std::min(row,rows-3);
        pack(blocks,pw,w+stride*i,stride);
        llmcpu_q8t_3x16(blocks,values+i*16,pw,panel,groups,rows*64);
    }
    const int whole = rows & ~15;
    for (int g=0; g<groups; ++g) {
        const float * y = values+rows*16*g;
        const int n=std::min(16,count-16*g);
        llmcpu_fold_scatter16(whole,v+16*g,y,0,n);
        for (int i=whole; i<rows; ++i)
            for (int j=0; j<n; ++j) v[g*16+j].output[i] = y[i*16+j];
    }
    return true;
}
#endif
