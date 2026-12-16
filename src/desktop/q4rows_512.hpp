#pragma once
#ifndef LLMCPU_TEST_AVX2_ONLY
#include "cpu.hpp"
#include "rows.h"
#include <cstdio>
#include <cstdlib>

extern "C" {
void llmcpu_q4raw_512(int, float *, const void *, const void *);
void llmcpu_q4raw_prep_512(int, void *, const void *);
void llmcpu_q4raw_prepared_512(int, float *, const void *, const void *);
void llmcpu_q4raw4_512(int, float *, const void *, const void *, int, size_t);
using llmcpu_q4dual_fn = void(int, float *, const void *, const void *, int, float *);
llmcpu_q4dual_fn llmcpu_q4dual_split;
llmcpu_q4dual_fn llmcpu_q4dual_t0_2;
void llmcpu_q4quad_split(int, const llmcpu_row *, const void *, const void *, int);
using llmcpu_q4rows_prepare_fn = void(int, void *, const llmcpu_row *);
using llmcpu_q4rows_dot_fn = void(int, float *, const void *, const void *);
#define LLMCPU_Q4ROWS_DECL(n) \
    llmcpu_q4rows_prepare_fn llmcpu_q4rows_pack##n; \
    llmcpu_q4rows_dot_fn llmcpu_q4rows_##n
LLMCPU_Q4ROWS_DECL(2);
LLMCPU_Q4ROWS_DECL(3);
LLMCPU_Q4ROWS_DECL(4);
LLMCPU_Q4ROWS_DECL(5);
LLMCPU_Q4ROWS_DECL(6);
LLMCPU_Q4ROWS_DECL(7);
LLMCPU_Q4ROWS_DECL(8);
#undef LLMCPU_Q4ROWS_DECL
}

template<size_t Capacity>
static bool llmcpu_q4rows512(int blocks, const char * weights, size_t stride, int64_t rows,
                             const llmcpu_row * vectors, int count, unsigned char (&scratch)[Capacity],
                             llmcpu_q4rows_dot_fn * const * q5 = nullptr) {
    if (count < 2 || count > 8 || blocks < 1 || rows < 1 || stride < size_t(blocks)*(q5 ? 176 : 144) ||
        size_t(rows) > SIZE_MAX/stride || !llmcpu_avx512()) return false;
    // Per K block, one 256-byte code array per token and three cache lines
    // of scales and sums per group of four. Split only unusually wide rows.
    int limit = count;
    while (limit >= 2 && size_t(blocks)*(256*limit + 192*((limit+3)/4)) > Capacity) --limit;
    if (limit < 2) return false;
    int groups = (count+limit-1)/limit;
    if (count < 2*groups) return false;

    static llmcpu_q4rows_prepare_fn * const prepare[] = {
        llmcpu_q4rows_pack2, llmcpu_q4rows_pack3, llmcpu_q4rows_pack4, llmcpu_q4rows_pack5,
        llmcpu_q4rows_pack6, llmcpu_q4rows_pack7, llmcpu_q4rows_pack8};
    static llmcpu_q4rows_dot_fn * const kernels[] = {
        llmcpu_q4rows_2, llmcpu_q4rows_3, llmcpu_q4rows_4, llmcpu_q4rows_5,
        llmcpu_q4rows_6, llmcpu_q4rows_7, llmcpu_q4rows_8};
    // Unsigned Q4 and Q5 codes multiply signed Q8 inputs directly, including -128.
    for (int t=0; t<count; --groups) {
        const int n = (count-t+groups-1)/groups;
        prepare[n-2](blocks,scratch,vectors+t);
        const auto kernel = (q5 ? q5 : kernels)[n-2];
        for (int64_t i=0; i<rows; ++i) {
            alignas(32) float values[8];
            kernel(blocks,values,weights+i*stride,scratch);
            for (int j=0; j<n; ++j) vectors[t+j].output[i] = values[j];
        }
        t += n;
    }
    if (q5) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q5_K rows AVX-512 VNNI\n");
        (void) trace;
    } else {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_K rows AVX-512 VNNI\n");
        (void) trace;
    }
    return true;
}
#endif
