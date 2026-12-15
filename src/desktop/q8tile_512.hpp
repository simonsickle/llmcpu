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

// Keep one or two 3×16 products in the existing worker panel. Each
// triple needs 24 full vectors until the last K slice. The low two
// flag bits select resuming an accumulator and reducing it to scores.
extern "C" void llmcpu_q8t_partial(int, void *, const void *, const void *, unsigned, float *);

template<int Groups, size_t Capacity>
static bool llmcpu_q40_split(int blocks, const char * w, size_t stride, int rows,
                              const llmcpu_row * v, unsigned char (&panel)[Capacity]) {
    static_assert(Groups==1 || Groups==2);
    constexpr int cols=16;
    constexpr size_t partial=8*cols*sizeof(float);
    const size_t sums=size_t((rows+2)/3)*3*partial;
    const size_t saved=Groups*sums;
    if (saved>=Capacity) return false;
    const int tile=int((Capacity-saved)/(Groups*576+208));
    if (!tile) return false;

    // Use equal slices where possible. For example, 280 blocks on a
    // 60-row strip with two groups fit as five slices of 56 blocks.
    const int slices=(blocks+tile-1)/tile;
    const int length=(blocks+slices-1)/slices;
    auto * x=panel+saved;
    auto * pw=x+Groups*576*length;
    for (int first=0; first<blocks; first+=length) {
        const int take=std::min(length,blocks-first);
        for (int g=0; g<Groups; ++g) {
            llmcpu_row inputs[cols];
            for (int i=0; i<cols; ++i) inputs[i]={v[g*cols+i].input+34*first,nullptr};
            if (llmcpu_q8t_x16(take,x+576*length*g,inputs)) return false;
        }
        const unsigned flags=(first ? 1u : 0u) | (first+take==blocks ? 2u : 0u);
        for (int row=0; row<rows; row+=3) {
            // The last triple can overlap its predecessor. Save its
            // chains at the logical row, not the repeated input row.
            const int i=std::min(row,rows-3);
            llmcpu_q40t_w3(take,pw,w+stride*i+18*first,stride);
            for (int g=0; g<Groups; ++g) {
                auto * base=panel+g*sums;
                // The last slice loads all 24 chains before compacting
                // their scores into the start of this group's storage.
                // The next live triple is at (row+3)*512, well past
                // the end of this store at (i+3)*64 bytes.
                llmcpu_q8t_partial(take,base+partial*row,pw,x+576*length*g,flags,
                                    reinterpret_cast<float *>(base)+i*cols);
            }
        }
    }
    // A late -128 in any group can still require the original dot.
    // Do not expose partial answers or a different rounding order.
    const int whole=rows&~15;
    for (int g=0; g<Groups; ++g) {
        const auto * y=reinterpret_cast<const float *>(panel+g*sums);
        llmcpu_fold_scatter16(whole,v+g*cols,y,0,cols);
        for (int i=whole; i<rows; ++i)
            for (int j=0; j<cols; ++j)
                v[g*cols+j].output[i]=y[i*cols+j];
    }
    return true;
}
#endif
