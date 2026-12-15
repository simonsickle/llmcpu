#pragma once
// Private to dispatch.cpp. AVX2-only test binaries do not link this object.
#ifndef LLMCPU_TEST_AVX2_ONLY
#include "cpu.hpp"
#include "ggml-cpu.h"
#include "rows.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

extern "C" {
void llmcpu_q8(int, float *, const void *, const void *);
void llmcpu_q5(int, float *, const void *, const void *);
uint32_t llmcpu_prepare_rows512(int, void *, const llmcpu_row *, int, int);
uint32_t llmcpu_prepare_unsigned512(int, void *, const llmcpu_row *, int, int);
using llmcpu_rows_fn = void(int, float *, const void *, const void *, size_t);
#define LLMCPU_ROWS(n) llmcpu_rows_fn llmcpu_rows8_##n, llmcpu_rows5_##n, llmcpu_rows4_##n
LLMCPU_ROWS(1);
LLMCPU_ROWS(2);
LLMCPU_ROWS(3);
LLMCPU_ROWS(4);
LLMCPU_ROWS(5);
LLMCPU_ROWS(6);
LLMCPU_ROWS(7);
LLMCPU_ROWS(8);
#undef LLMCPU_ROWS
llmcpu_rows_fn llmcpu_rows5c_5, llmcpu_rows5c_6, llmcpu_rows5c_7, llmcpu_rows5c_8;
}

// A strip can have nonadjacent inputs and outputs. Keep all scores in the
// original order, including the exceptional -128 case in GGML's signed dot.
template<size_t Capacity>
static bool llmcpu_rows512(ggml_type type, int blocks, const char * weights, size_t stride,
                           int64_t rows, const llmcpu_row * vectors, int count,
                           unsigned char (&scratch)[Capacity], bool compact5=false) {
    const bool q8 = type == GGML_TYPE_Q8_0;
    const bool q4 = type == GGML_TYPE_Q4_0;
    if (count < 1 || count > 8 || blocks < 1 || size_t(blocks) > Capacity/96 || rows < 16 ||
        stride < size_t(blocks)*(q8 ? 34 : q4 ? 18 : 22) || size_t(rows) > SIZE_MAX/stride || !llmcpu_avx512()) return false;
    // Leave explicit choices of the experimental kernels intact.
    static const bool dual = [] {
        const char * s = std::getenv("LLMCPU_Q8_DUAL");
        return s && s[0]>='1' && s[0]<='3' && !s[1];
    }();
    static const bool no_three = std::getenv("LLMCPU_NO_THREE") != nullptr;
    if ((q8 && dual && (count == 2 || count == 4)) || (no_three && count == 3)) return false;

    // Five to eight inputs can use 32 bytes each, otherwise 64.
    // If the panel is too large, splitting leaves at most four inputs
    // per group. Check all groups for -128 before the first store.
    int tile = count;
    const int pitch = (q8 || q4 || compact5) && count>=5 ? 32 : 64;
    const int zero = q8 ? 128 : q4 ? 8 : 16;
    if (size_t(blocks)*(pitch*count+32) > Capacity) {
        const int limit = int((Capacity/size_t(blocks)-32)/64);
        const int groups = (count+limit-1)/limit;
        tile = (count+groups-1)/groups;
        for (int t=tile; t<count; t+=tile)
            if (llmcpu_prepare_rows512(blocks,scratch,vectors+t,std::min(tile,count-t),zero)) return false;
    }

    static llmcpu_rows_fn * const q8_rows[] = {
        llmcpu_rows8_1, llmcpu_rows8_2, llmcpu_rows8_3, llmcpu_rows8_4,
        llmcpu_rows8_5, llmcpu_rows8_6, llmcpu_rows8_7, llmcpu_rows8_8};
    static llmcpu_rows_fn * const q5_rows[] = {
        llmcpu_rows5_1, llmcpu_rows5_2, llmcpu_rows5_3, llmcpu_rows5_4,
        llmcpu_rows5_5, llmcpu_rows5_6, llmcpu_rows5_7, llmcpu_rows5_8};
    static llmcpu_rows_fn * const q4_rows[] = {
        llmcpu_rows4_1, llmcpu_rows4_2, llmcpu_rows4_3, llmcpu_rows4_4,
        llmcpu_rows4_5, llmcpu_rows4_6, llmcpu_rows4_7, llmcpu_rows4_8};
    static llmcpu_rows_fn * const q5_compact[] = {
        llmcpu_rows5c_5, llmcpu_rows5c_6, llmcpu_rows5c_7, llmcpu_rows5c_8};
    const bool compact = pitch==32 && tile>=5;
    const auto prepare = compact ? llmcpu_prepare_unsigned512 : llmcpu_prepare_rows512;
    for (int t=0; t<count; t+=tile) {
        const int n = std::min(tile,count-t);
        if (prepare(blocks,scratch,vectors+t,n,compact ? 128 : zero)) return false;
        const int step = n <= 4 ? 8 : 4;
        const auto kernel = (compact && compact5) ? q5_compact[n-5] :
                            (q8 ? q8_rows : q4 ? q4_rows : q5_rows)[n-1];
        // Advance four or eight independent streams monotonically through
        // this worker's strip. Adjacent rows would reset every stream after
        // each kernel call and slow matrices larger than the last-level cache.
        const int64_t length = rows/step;
        for (int64_t i=0; i<length; ++i) {
            alignas(64) float values[32];
            kernel(blocks,values,weights+i*stride,scratch,length*stride);
            for (int j=0; j<n; ++j)
                for (int r=0; r<step; ++r)
                    vectors[t+j].output[i+r*length] = values[j*step+r];
        }
        const auto single = q8 ? llmcpu_q8 : llmcpu_q5;
        for (int64_t i=length*step; i<rows; ++i)
            for (int j=0; j<n; ++j)
                if (q4)
                    ggml_get_type_traits_cpu(type)->vec_dot(blocks*32,vectors[t+j].output+i,0,
                        weights+i*stride,0,vectors[t+j].input,0,1);
                else
                    single(blocks,vectors[t+j].output+i,weights+i*stride,vectors[t+j].input);
    }
    if (compact && compact5) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q5_0 compact rows AVX-512 VNNI\n");
        (void) trace;
    } else if (q4) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_0 raw rows AVX-512 VNNI\n");
        (void) trace;
    } else if (q8) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q8_0 rows AVX-512 VNNI\n");
        (void) trace;
    } else {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q5_0 rows AVX-512 VNNI\n");
        (void) trace;
    }
    return true;
}
#endif
