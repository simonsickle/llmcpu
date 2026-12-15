#pragma once
#ifndef LLMCPU_TEST_AVX2_ONLY
#include "cpu.hpp"
#include "rows.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

extern "C" {
uint32_t llmcpu_mxprepare512(int, void *, const llmcpu_row *, int);
using llmcpu_mx_fn = void(int, float *, const void *, const void *, size_t);
llmcpu_mx_fn llmcpu_mxrows_1, llmcpu_mxrows_2, llmcpu_mxrows_3, llmcpu_mxrows_4;
llmcpu_mx_fn llmcpu_mxrows_5, llmcpu_mxrows_6, llmcpu_mxrows_7, llmcpu_mxrows_8;
}

template<size_t Capacity>
static bool llmcpu_mxrows512(int blocks, const char * weights, size_t stride, int64_t rows,
                             const llmcpu_row * vectors, int count, unsigned char (&scratch)[Capacity]) {
    if (count<1 || count>8 || blocks<2 || blocks%2 || rows<16 || rows%4 ||
        stride<size_t(blocks)*17 || size_t(rows)>SIZE_MAX/stride || !llmcpu_avx512()) return false;
    // Odd block counts require GGML's separate scalar tail. A -128
    // activation needs signed-byte negation and defers the entire strip.
    const int pairs = blocks/2;
    const int step = count>4 ? 2 : 4;
    if (size_t(pairs)*(128*count+64) > Capacity) return false;
    if (llmcpu_mxprepare512(pairs,scratch,vectors,count)) return false;

    static llmcpu_mx_fn * const kernels[] = {
        llmcpu_mxrows_1,llmcpu_mxrows_2,llmcpu_mxrows_3,llmcpu_mxrows_4,
        llmcpu_mxrows_5,llmcpu_mxrows_6,llmcpu_mxrows_7,llmcpu_mxrows_8};
    // Keep two or four sequential streams, even when pitch is padded.
    const int64_t length = rows/step;
    for (int64_t i=0; i<length; ++i) {
        alignas(64) float values[16];
        kernels[count-1](pairs,values,weights+i*stride,scratch,length*stride);
        for (int j=0; j<count; ++j)
            for (int r=0; r<step; ++r)
                vectors[j].output[i+r*length] = values[j*step+r];
    }
    static const bool trace = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu MXFP4 rows AVX-512 VNNI\n");
    (void)trace;
    return true;
}
#endif
