#pragma once
#include "mxrows_512.hpp"
#include <cstddef>
#include <cstdint>

extern "C" {
decltype(llmcpu_mxprepare512) llmcpu_mxc_prepare;
llmcpu_mx_fn llmcpu_mxc_5, llmcpu_mxc_6, llmcpu_mxc_7, llmcpu_mxc_8;
}

namespace compact {
constexpr size_t capacity = 256*576;
constexpr size_t bytes(int blocks, int count) {
    return size_t(blocks/2)*(64*count+64);
}

// Match the public MXFP4 route in llmcpu_use_pairs before either
// benchmark arm. Unsupported shapes must leave the output intact.
inline bool allowed(int blocks, size_t stride, int64_t rows, int count) {
    return blocks >= 2 && blocks <= 256 && blocks%2==0 && count >= 5 && count <= 8 &&
           rows >= 16 && rows%4==0 && stride >= size_t(blocks)*17 &&
           size_t(rows) <= SIZE_MAX/stride &&
           llmcpu_use_pairs(GGML_TYPE_MXFP4,32*blocks,stride,rows,count);
}

// This is the fast kernel body only. The ordinary dot remains responsible
// for odd blocks, narrow panels, unsupported dispatch and signed -128.
inline bool product(int blocks, const char *weights, size_t stride, int64_t rows,
                    const llmcpu_row *vectors, int count, void *scratch, size_t space) {
    if (!allowed(blocks,stride,rows,count) || !weights || !vectors || !scratch ||
        space < bytes(blocks,count) || !llmcpu_avx512()) return false;
    const int pairs=blocks/2;
    if (llmcpu_mxc_prepare(pairs,scratch,vectors,count)) return false;
    static llmcpu_mx_fn * const kernels[] = {
        llmcpu_mxc_5,llmcpu_mxc_6,llmcpu_mxc_7,llmcpu_mxc_8};
    const int64_t length=rows/2;
    for (int64_t i=0; i<length; ++i) {
        alignas(64) float values[16];
        kernels[count-5](pairs,values,weights+i*stride,scratch,length*stride);
        for (int j=0; j<count; ++j)
            for (int r=0; r<2; ++r)
                vectors[j].output[i+r*length]=values[j*2+r];
    }
    return true;
}
} // namespace compact
